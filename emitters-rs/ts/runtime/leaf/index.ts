/**
 * Native leaf dispatcher for the Norma-on-TypeScript port: one route table per
 * effect family, merged into the tier-one `sermo` handler shape.
 *
 * Mirrors the Go bridge (`runtime/go/leaf.go`) and the shared Rust leaf
 * contract (`crates/faber-leaf/src/`): the opener is one expression, a bare
 * value or a list, and flattening it here gives every family the positional
 * arguments the Go `leafOpenerArgs`/`leafArgInt` pair sees. A family is only
 * added to `LEAF_FAMILIES` once every route in it has a handler.
 */
// @ts-ignore TS5097: Node requires the source extension.
import type { Handler } from "../routes.ts";
// @ts-ignore TS5097: Node requires the source extension.
import { clockRoutes } from "./clock.ts";
// @ts-ignore TS5097: Node requires the source extension.
import { entropyRoutes } from "./entropy.ts";
// @ts-ignore TS5097: Node requires the source extension.
import { fsRoutes } from "./fs.ts";
// @ts-ignore TS5097: Node requires the source extension.
import { httpClientRoutes } from "./http.ts";
// @ts-ignore TS5097: Node requires the source extension.
import { processRoutes } from "./process.ts";
// @ts-ignore TS5097: Node requires the source extension.
import { tcpRoutes } from "./tcp.ts";
// @ts-ignore TS5097: Node requires the source extension.
import { websocketRoutes } from "./websocket.ts";
// @ts-ignore TS5097: Node requires the source extension.
import { leafArgs, leafInt, leafNoArgs, routeHandlerFromFamilies, type LeafFamily, type LeafRoute } from "./wire.ts";

export { leafArgs, leafInt, leafNoArgs, type LeafFamily, type LeafRoute };

/** Every family this runtime serves, in route-name order. */
const LEAF_FAMILIES: LeafFamily[] = [
  clockRoutes,
  entropyRoutes,
  fsRoutes,
  httpClientRoutes,
  processRoutes,
  tcpRoutes,
  websocketRoutes,
];

/**
 * Look one route up across the families and wrap it in the tier-one `sermo`
 * handler shape. The wrapper is failable: a leaf fault becomes the channel
 * error rather than escaping as a host exception.
 */
export function routeHandler(route: string): Handler | undefined {
  return routeHandlerFromFamilies(LEAF_FAMILIES, route);
}
