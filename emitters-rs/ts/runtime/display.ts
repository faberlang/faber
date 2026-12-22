/**
 * Faber TypeScript runtime — the `display` namespace.
 *
 * Generated TypeScript files `import { display } from "@faber/runtime"` and
 * call `display.value(x, hint)` instead of inlining the family into every
 * emitted file (the package re-exports this module as the `display`
 * namespace).
 *
 * The helpers mirror the former inline emission exactly: display formatting
 * produced by this package is byte-identical to the compiler-inlined text.
 */

/**
 * Display hints select how a value renders for `nota`/`scriptum` output.
 * String hints cover the primitive carriers; object hints add collection
 * shape (nullable, list, tensor, sparse, map, set).
 */
export type DisplayHint =
  | "unknown"
  | "textus"
  | "ascii"
  | "numerus"
  | "fractus"
  | "bivalens"
  | "nihil"
  | "vacuum"
  | "valor"
  | "instans"
  | "regex"
  | { kind: "nullable"; inner: DisplayHint }
  | { kind: "bits"; width: 8 | 16 | 32 | 64 }
  | { kind: "lista"; element: DisplayHint }
  | { kind: "tensor"; element: DisplayHint }
  | { kind: "matrix"; element: DisplayHint }
  | { kind: "sparsa"; element: DisplayHint }
  | { kind: "map"; key: DisplayHint; value: DisplayHint }
  | { kind: "set"; element: DisplayHint };

/**
 * The words a program prints for a `bivalens` and for the null value. The
 * print locale is the code locale: Latin code prints `verum`/`falsum`/`nihil`,
 * English code prints `true`/`false`/`none`. Every renderer takes the tokens
 * as an optional last argument that defaults to the Latin set.
 */
export interface DisplayTokens {
  true_: string;
  false_: string;
  none: string;
}

/** The Latin tokens, the default of every renderer. */
export const LATIN_TOKENS: DisplayTokens = { true_: "verum", false_: "falsum", none: "nihil" };

/** Render any value under a display hint. */
export function value(
  subject: any,
  hint: DisplayHint = "unknown",
  tokens: DisplayTokens = LATIN_TOKENS,
): string {
  if (typeof hint === "object") {
    if (hint.kind === "nullable") {
      return subject === null || subject === undefined ? tokens.none : value(subject, hint.inner, tokens);
    }
    if (hint.kind === "bits") {
      return bits(subject, hint.width);
    }
    if (hint.kind === "lista") {
      return list(subject, hint.element, tokens);
    }
    if (hint.kind === "tensor") {
      return tensor(subject, hint.element, tokens);
    }
    if (hint.kind === "matrix") {
      return matrix(subject, hint.element, tokens);
    }
    if (hint.kind === "sparsa") {
      return sparsa(subject, hint.element, tokens);
    }
    if (hint.kind === "map") {
      return map(subject, hint.key, hint.value, tokens);
    }
    return list(subject, hint.element, tokens);
  }
  if (subject === null || subject === undefined) {
    return hint === "vacuum" ? "vacuum" : tokens.none;
  }
  switch (hint) {
    case "bivalens":
      return subject ? tokens.true_ : tokens.false_;
    case "fractus":
      return fractus(subject);
    case "nihil":
      return tokens.none;
    case "vacuum":
      return "vacuum";
    case "valor":
      return valor(subject, tokens);
    case "regex":
      return String(subject);
    case "textus":
    case "ascii":
    case "instans":
      return String(subject);
    case "numerus":
      return numerus(subject);
    default:
      return valor(subject, tokens);
  }
}

/**
 * Render a raw-bits value (`b8`/`b16`/`b32` as a number, `b64` as a bigint)
 * as lowercase hex at the type's full width: `0x7f` for a b8, `0x007f` for a
 * b16, sixteen digits for a b64.
 */
export function bits(subject: any, width: 8 | 16 | 32 | 64): string {
  return "0x" + BigInt(subject).toString(16).padStart(width / 4, "0");
}

/**
 * Render an integer carried as a JS number. Beyond 2^53 - 1 `String(value)`
 * falls back to shortest round-trip digits padded with zeros (`-2^63` prints
 * `-9223372036854776000`); `BigInt(value).toString()` prints the exact integer
 * the number holds.
 */
export function numerus(subject: any): string {
  if (typeof subject === "number" && Number.isInteger(subject) && Math.abs(subject) > Number.MAX_SAFE_INTEGER) {
    return BigInt(subject).toString();
  }
  return String(subject);
}

/**
 * Render an f64 fractus as text, byte-identical to the MIR runner and the Rust
 * runtime: a float with a zero fraction prints its exact decimal expansion with
 * one fraction digit (`18446744073709551616.0`, `-0.0`); every other finite
 * value prints its shortest round-trip digits in plain positional form, never
 * an exponent; infinities print `inf` / `-inf`; NaN prints `NaN`.
 */
export function fractus(subject: any): string {
  const n = Number(subject);
  if (Number.isNaN(n)) {
    return "NaN";
  }
  if (!Number.isFinite(n)) {
    return n < 0 ? "-inf" : "inf";
  }
  if (Object.is(n, -0)) {
    return "-0.0";
  }
  if (Number.isInteger(n)) {
    return `${BigInt(n)}.0`;
  }
  // JS prints a non-integral number with an exponent only below 1e-6.
  const text = String(n);
  const small = /^(-?)(\d)(?:\.(\d+))?e-(\d+)$/.exec(text);
  if (small === null) {
    return text;
  }
  return `${small[1]}0.${"0".repeat(Number(small[4]) - 1)}${small[2]}${small[3] ?? ""}`;
}

/** Render a list/array under an element hint. */
export function list(subject: any, element: DisplayHint, tokens: DisplayTokens = LATIN_TOKENS): string {
  if (subject === null || subject === undefined) {
    return tokens.none;
  }
  return `[${Array.from(subject as Array<any>).map((item) => value(item, element, tokens)).join(", ")}]`;
}

/** Render a dense tensor under an element hint. */
export function tensor(subject: any, element: DisplayHint, tokens: DisplayTokens = LATIN_TOKENS): string {
  if (subject === null || subject === undefined) {
    return tokens.none;
  }
  if (typeof subject.flatten === "function") {
    return list(subject.flatten(), element, tokens);
  }
  if (Array.isArray(subject.data)) {
    return list(subject.data, element, tokens);
  }
  return valor(subject, tokens);
}

/** Render a matrix as its rows, each row a list under the element hint. */
export function matrix(subject: any, element: DisplayHint, tokens: DisplayTokens = LATIN_TOKENS): string {
  if (subject === null || subject === undefined) {
    return tokens.none;
  }
  if (!Array.isArray(subject.data) || !Array.isArray(subject.shape) || subject.shape.length !== 2) {
    return valor(subject, tokens);
  }
  const [rows, columns] = subject.shape as [number, number];
  const lines: string[] = [];
  for (let row = 0; row < rows; row++) {
    lines.push(list(subject.data.slice(row * columns, (row + 1) * columns), element, tokens));
  }
  return `[${lines.join(", ")}]`;
}

/** Render a sparse tensor under an element hint. */
export function sparsa(subject: any, element: DisplayHint, tokens: DisplayTokens = LATIN_TOKENS): string {
  if (subject === null || subject === undefined) {
    return tokens.none;
  }
  if (typeof subject.densata === "function") {
    return tensor(subject.densata(), element, tokens);
  }
  return valor(subject, tokens);
}

/** Render a map/record under key and value hints. */
export function map(
  subject: any,
  keyHint: DisplayHint,
  valueHint: DisplayHint,
  tokens: DisplayTokens = LATIN_TOKENS,
  sorted: boolean = valueHint === "valor",
): string {
  if (subject === null || subject === undefined) {
    return tokens.none;
  }
  const entries = subject instanceof Map ? Array.from(subject.entries()) : Object.entries(subject);
  // A map of `valor` data is a dynamic document: it prints its keys in sorted
  // (code point) order, as the runner does, whatever the insertion order. A
  // genus behind a valor keeps its declaration order (the caller passes false).
  if (sorted) {
    entries.sort(([a], [b]) => keyCompare(String(a), String(b)));
  }
  return `{${entries.map(([key, item]) => `${JSON.stringify(value(key, keyHint, tokens))}: ${value(item, valueHint, tokens)}`).join(", ")}}`;
}

/**
 * Three-way key compare in Unicode code-point order, the same order as
 * `order.textCompare`. Kept local: generated code compiles `display.ts` on its
 * own, without the runtime's import settings.
 */
function keyCompare(a: string, b: string): number {
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) {
    let x = a.charCodeAt(i);
    let y = b.charCodeAt(i);
    if (x === y) continue;
    if (x >= 0xd800) x += x >= 0xe000 ? -0x800 : 0x2000;
    if (y >= 0xd800) y += y >= 0xe000 ? -0x800 : 0x2000;
    return x - y;
  }
  return a.length - b.length;
}

/** Render a Faber valor (dynamic value carrier) as text. */
export function valor(subject: any, tokens: DisplayTokens = LATIN_TOKENS): string {
  if (
    subject !== null &&
    typeof subject === "object" &&
    typeof subject.__faberValorTag === "string"
  ) {
    return taggedValor(subject, tokens);
  }
  if (subject === null || subject === undefined) {
    return tokens.none;
  }
  if (typeof subject === "boolean") {
    return subject ? tokens.true_ : tokens.false_;
  }
  if (typeof subject === "number") {
    // A bare JS number is a numerus unless it can only be a float (fractional,
    // non-finite or beyond the integer range).
    return Number.isInteger(subject) && Math.abs(subject) < 1e21
      ? String(subject)
      : fractus(subject);
  }
  if (typeof subject === "string") {
    return subject;
  }
  if (Array.isArray(subject)) {
    return list(subject, "valor", tokens);
  }
  if (typeof subject.text === "function") {
    return String(subject.text());
  }
  if (typeof subject.toString === "function" && subject.toString !== Object.prototype.toString) {
    return String(subject);
  }
  return map(subject, "textus", "valor", tokens);
}

/**
 * Unbox valor tags so a nota of valor prints `42` / `[1, 2]` / `{…}` rather
 * than `Numerus(42)` / `Lista([...])` (mirrors Faber/rust `display_valor`).
 */
export function taggedValor(subject: any, tokens: DisplayTokens = LATIN_TOKENS): string {
  const payload = subject.__faberValorPayload;
  switch (subject.__faberValorTag) {
    case "Nihil":
      return tokens.none;
    case "Bivalens":
      return payload ? tokens.true_ : tokens.false_;
    case "Numerus":
      return String(payload);
    case "Fractus":
      return fractus(payload);
    case "Textus":
      return String(payload);
    case "Instans":
      return String(payload);
    case "Octeti":
      return `<${Array.isArray(payload) ? payload.length : 0} bytes>`;
    case "Lista":
      return list(payload, "valor", tokens);
    case "Tabula":
      return map(payload, "textus", "valor", tokens, subject.__faberValorKind === undefined);
    default:
      return valor(payload, tokens);
  }
}
