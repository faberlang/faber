const ENUM_KEY = Symbol.for("faber.variant.enum");

/** Keep tagged objects plain, with a non-enumerable construction-literal display. */
export function value<T extends object>(value: T, display: () => string, enumId?: string): T {
  Object.defineProperty(value, "toString", { value: display });
  if (enumId !== undefined) {
    Object.defineProperty(value, ENUM_KEY, { value: enumId });
  }
  return value;
}
