/**
 * Node entry point for `@faber/runtime`: registers the Node-only native leaves
 * (`fs`, `process`, `tcp`, `http`, `websocket`) onto `sermo` and re-exports the
 * shared runtime namespaces from `index.ts`.
 */

// @ts-ignore TS5097: the `.ts` extension is required by Node, not by tsc.
import * as runtime from "./index.ts";
// @ts-ignore TS5097: the `.ts` extension is required by Node, not by tsc.
import { routeHandler as nodeLeafRouteHandler } from "./leaf/index.ts";

runtime.sermo.setLeafRouteHandler(nodeLeafRouteHandler);

// @ts-ignore TS5097: the `.ts` extension is required by Node, not by tsc.
export * from "./index.ts";
