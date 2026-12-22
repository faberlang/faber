/**
 * Browser-safe native leaf dispatcher for `@faber/runtime`: includes only the
 * families that carry no Node built-in module imports (`clock` and `entropy`).
 * Node-only leaves (`fs`, `process`, `tcp`, `http`, `websocket`) stay in
 * `leaf/index.ts` and are registered by `node.ts`.
 */
// @ts-ignore TS5097: Node requires the source extension.
import type { Handler } from "../routes.ts";
// @ts-ignore TS5097: Node requires the source extension.
import { clockRoutes } from "./clock.ts";
// @ts-ignore TS5097: Node requires the source extension.
import { entropyRoutes } from "./entropy.ts";
// @ts-ignore TS5097: Node requires the source extension.
import { routeHandlerFromFamilies, type LeafFamily } from "./wire.ts";

/** Browser-safe leaf families in route-name order. */
const BROWSER_LEAF_FAMILIES: readonly LeafFamily[] = [
  clockRoutes,
  entropyRoutes,
];

/** Look up one browser-safe leaf route, or `undefined` when unavailable on browsers. */
export function routeHandler(route: string): Handler | undefined {
  return routeHandlerFromFamilies(BROWSER_LEAF_FAMILIES, route);
}
