// @ts-ignore TS5097: Node loads the source extension; consumer tsc does not.
import { raise } from "./trap.ts";
/** Conversation, frame and lifecycle carriers for generated TypeScript. */
// @ts-ignore TS5097: Node requires the source extension.
import * as routes from "./routes.ts";
// @ts-ignore TS5097: Node requires the source extension.
import { routeHandler as consoleRouteHandler } from "./console.ts";
// @ts-ignore TS5097: Node requires the source extension.
import { routeHandler as defaultLeafRouteHandler } from "./leaf/browser.ts";

type LeafRouteLookup = (route: string) => routes.Handler | undefined;
let activeLeafRouteHandler: LeafRouteLookup = defaultLeafRouteHandler;

/** Install a host-specific leaf route lookup (`node.ts` registers the Node leaves). */
export function setLeafRouteHandler(handler: LeafRouteLookup): void {
    activeLeafRouteHandler = handler;
}

type Duplicate = <T>(value: T) => T;

export type Status =
    { tag: "request" }
    | { tag: "item" }
    | { tag: "byte" }
    | { tag: "bulk" }
    | { tag: "done" }
    | { tag: "error" }
    | { tag: "cancel" };

/**
 * A status carrying the runner's display name (`status.done`). `display.valor`
 * prints an object through its own `toString`, so the label must live on the
 * value; a plain `{ tag }` would print as a map.
 */
function status(tag: Status["tag"]): Status {
    return Object.defineProperty({ tag }, "toString", { value: () => `status.${tag}` }) as Status;
}
/** Singleton status members. Faber `status.done` is this value, not a local binding. */
export const Request = status("request");
export const Item = status("item");
export const Byte = status("byte");
export const Bulk = status("bulk");
export const Done = status("done");
const ErrorStatus = status("error");
export { ErrorStatus as Error };
export const Cancel = status("cancel");
export class Scrinium<T> {
    id: string | null;
    parent_id: string | null;
    call: string;
    status: Status;
    data: T;
    created_ms: number;
    from: string | null;
    trace: any;
    constructor(init: { id?: string | null; parent_id?: string | null; call?: string; status: Status; data: T; created_ms?: number; from?: string | null; trace?: any }) {
        this.id = init.id ?? null;
        this.parent_id = init.parent_id ?? null;
        this.call = init.call ?? "runtime:echo";
        this.status = init.status;
        this.data = init.data;
        this.created_ms = init.created_ms ?? Date.now();
        this.from = init.from ?? null;
        this.trace = init.trace ?? null;
    }
}
export class Meus<T> {
    private readonly source: Sermo;
    constructor(source: Sermo) { this.source = source; }
    sink(value: T): void {
        this.source.pushOutgoing(value);
    }
    flush(): void {
        this.source.flushOutgoing();
    }
    fini(): Status {
        this.source.finishOutgoing();
        return status("done");
    }
}
export class Tuus<T> {
    private readonly source: Sermo;
    constructor(source: Sermo) { this.source = source; }
    accipe(): Scrinium<T> | null {
        return this.source.nextInbound<T>();
    }
    cursor(): Iterable<Scrinium<T>> & AsyncIterable<Scrinium<T>> {
        return this.source.cursor<T>();
    }
    exhauri(): T[] {
        return Array.from(this.cursor(), (frame) => frame.data);
    }
    fini(): Status {
        return this.source.finishInbound();
    }
}

type FaberSermoLifecycle = {
    task: unknown;
    cancelled: boolean;
    released: boolean;
    closed: boolean;
};

type FaberSermoFinalizationRegistry = {
    register(target: object, heldValue: FaberSermoLifecycle, unregisterToken?: object): void;
    unregister(unregisterToken: object): void;
};

type FaberSermoFinalizationRegistryConstructor = new <T>(cleanup: (heldValue: T) => void) => FaberSermoFinalizationRegistry;

const FaberFinalizationRegistry = (globalThis as any).FinalizationRegistry as FaberSermoFinalizationRegistryConstructor | undefined;

/** Keeps a terminal frame payload intact until a typed `⇥` boundary reads it. */
class SermoFrameFault extends Error {
    readonly data: unknown;
    readonly __faberTrap = true;
    constructor(data: unknown) {
        const record = data !== null && typeof data === "object" ? (data as { kind?: unknown }) : null;
        super(typeof data === "string" ? data : typeof record?.kind === "string" ? record.kind : `channel materialization terminal error: ${String(data)}`);
        this.name = "SermoFrameFault";
        this.data = data;
    }
}

/** The `{kind, path}` crossing record of a failed frame materialization. */
export function faultRecord(err: unknown): { kind: string; path: string } {
    const payload = err instanceof SermoFrameFault ? err.data : err;
    if (payload !== null && typeof payload === "object") {
        const record = payload as { kind?: unknown; path?: unknown };
        return {
            kind: typeof record.kind === "string" ? record.kind : "",
            path: typeof record.path === "string" ? record.path : "",
        };
    }
    return { kind: "", path: "" };
}

function __faberReleaseSermo(lifecycle: FaberSermoLifecycle): void {
    if (lifecycle.released) { return; }
    lifecycle.released = true;
    lifecycle.task = null;
}

function __faberAbandonSermo(lifecycle: FaberSermoLifecycle): void {
    if (lifecycle.closed) { return; }
    lifecycle.closed = true;
    lifecycle.cancelled = true;
    const task = lifecycle.task as { return?: (value?: unknown) => unknown } | null;
    if (task !== null && typeof task.return === "function") { void task.return(undefined); }
    __faberReleaseSermo(lifecycle);
}

type FaberRouteTier = "static" | "builtin" | "none";

function unboxValor(value: unknown): unknown {
    if (value === null || typeof value !== "object") {
        return value;
    }
    if (typeof (value as any).__faberValorTag === "string") {
        return unboxValor((value as any).__faberValorPayload);
    }
    if (Array.isArray(value)) {
        return value.map(unboxValor);
    }
    return value;
}

// Source metadata belongs to the item, not its public payload or the conversation opener.
const floatItems = new WeakSet<Scrinium<unknown>>();

export class Sermo {
    private static nextId = 0;
    private static readonly finalizers: FaberSermoFinalizationRegistry | null = FaberFinalizationRegistry === undefined ? null : new FaberFinalizationRegistry((lifecycle: FaberSermoLifecycle) => __faberAbandonSermo(lifecycle));
    readonly id: number;
    readonly route: string;
    readonly tier: FaberRouteTier;
    state: "open" | "finished" = "open";
    private readonly lifecycle: FaberSermoLifecycle;
    private readonly callerToken: object = {};
    private readonly duplicate: Duplicate;
    private readonly inbound: Scrinium<any>[];
    private pull: (() => Scrinium<any>) | null = null;
    private pullAsync: (() => Promise<Scrinium<any>>) | null = null;
    private readonly outgoing: Scrinium<any>[] = [];
    private inboundTerminal: Status | null = null;
    private inboundError: unknown = null;
    private producerTerminal: Status | null = null;
    private producerData: unknown = null;
    private outgoingClosed = false;
    private constructor(route: string, tier: FaberRouteTier, inbound: Scrinium<any>[], duplicate: Duplicate) {
        this.duplicate = duplicate;
        this.id = Sermo.nextId++;
        this.route = route;
        this.tier = tier;
        this.inbound = inbound;
        this.lifecycle = { task: null, cancelled: false, released: false, closed: false };
        Sermo.finalizers?.register(this.callerToken, this.lifecycle, this.callerToken);
    }
    static open(route: string, opener: unknown, duplicate: Duplicate, openerIsFloat = false): Sermo {
        const handler = routes.table().get(route);
        if (handler !== undefined) {
            return Sermo.serve(route, handler, opener, duplicate);
        }
        if (route === "runtime:echo") {
            const conversation = new Sermo(route, "builtin", [], duplicate);
            conversation.inbound.push(conversation.itemFrame(opener, openerIsFloat), conversation.frame("done", null));
            conversation.completeProducer(conversation.inbound[conversation.inbound.length - 1]);
            return conversation;
        }
        if (route === "processus:exi") {
            const code = typeof opener === "number" || typeof opener === "bigint" ? Number(opener) : NaN;
            if (!Number.isInteger(code)) {
                throw raise("processus:exi code must be an integer", 70); // 70: ProgramLogic
            }
            (globalThis as any).process.exit(code);
        }
        if (route.startsWith("cuda:") || route.startsWith("gpu:")) {
            const conversation = new Sermo(route, "builtin", [new Scrinium<any>({ status: status("done"), data: null, call: route })], duplicate);
            conversation.completeProducer(conversation.inbound[0]);
            return conversation;
        }
        const consoleHandler = consoleRouteHandler(route);
        if (consoleHandler !== undefined) {
            return Sermo.serve(route, consoleHandler, opener, duplicate, "builtin");
        }
        const leafHandler = activeLeafRouteHandler(route);
        if (leafHandler !== undefined) {
            return Sermo.serve(route, leafHandler, opener, duplicate, "builtin");
        }
        throw new Error(`unsupported TypeScript channel route: ${route}`); // Internal invariant: fails natively because the route registry only emits known route names.
    }
    private static serve(
        route: string,
        handler: routes.Handler,
        opener: unknown,
        duplicate: Duplicate,
        tier: FaberRouteTier = "static",
    ): Sermo {
        const conversation = new Sermo(route, tier, [], duplicate);
        const rawInput = duplicate(opener);
        const input = tier === "builtin" ? unboxValor(rawInput) : rawInput;
        switch (handler.kind) {
            case "sync": {
                try {
                    const frames = conversation.replyFrames(handler, handler.run(input));
                    conversation.inbound.push(...frames);
                    conversation.completeProducer(frames[frames.length - 1]);
                } catch (err) {
                    const frame = conversation.frame("error", err);
                    conversation.inbound.push(frame);
                    conversation.completeProducer(frame);
                }
                break;
            }
            case "cursor": {
                const task = handler.run(input) as Iterator<unknown, unknown>;
                conversation.lifecycle.task = task;
                conversation.pull = () => {
                    if (conversation.lifecycle.cancelled) { return conversation.frame("cancel", null); }
                    try {
                        return conversation.cursorFrame(handler, task.next());
                    } catch (err) {
                        const frame = conversation.frame("error", err);
                        conversation.completeProducer(frame);
                        return frame;
                    }
                };
                break;
            }
            case "async": {
                let task: Promise<Scrinium<any>[]>;
                let immediateError: Scrinium<any> | null = null;
                try {
                    task = Promise.resolve(handler.run(input)).then(
                        (result) => {
                            const frames = conversation.replyFrames(handler, result);
                            conversation.completeProducer(frames[frames.length - 1]);
                            return frames;
                        },
                        (err) => {
                            const frame = conversation.frame("error", err);
                            conversation.completeProducer(frame);
                            return [frame];
                        },
                    );
                } catch (err) {
                    immediateError = conversation.frame("error", err);
                    task = Promise.resolve([immediateError]);
                }
                if (immediateError !== null) { conversation.completeProducer(immediateError); }
                let buffered: Scrinium<any>[] | null = null;
                conversation.pullAsync = async () => {
                    if (buffered === null) { buffered = await task; }
                    const frame = buffered.shift() ?? conversation.frame("done", null);
                    if (buffered.length === 0) { conversation.pullAsync = null; }
                    return frame;
                };
                break;
            }
            case "async-cursor": {
                const task = handler.run(input) as AsyncIterator<unknown, unknown>;
                conversation.lifecycle.task = task;
                conversation.pullAsync = async () => {
                    if (conversation.lifecycle.cancelled) { return conversation.frame("cancel", null); }
                    try {
                        return conversation.cursorFrame(handler, await task.next());
                    } catch (err) {
                        const frame = conversation.frame("error", err);
                        conversation.completeProducer(frame);
                        return frame;
                    }
                };
                break;
            }
        }
        return conversation;
    }
    private frame(tag: "item" | "done" | "error" | "cancel", data: unknown): Scrinium<any> {
        return new Scrinium<any>({ status: status(tag), data, call: this.route });
    }
    private itemFrame(data: unknown, isFloat: boolean | undefined): Scrinium<any> {
        const frame = this.frame("item", data);
        if (isFloat) { floatItems.add(frame); }
        return frame;
    }
    private completeProducer(frame: Scrinium<any>): void {
        if (this.producerTerminal !== null) { return; }
        this.producerTerminal = frame.status;
        this.producerData = frame.data;
        this.release();
    }
    private replyFrames(handler: routes.Handler, result: unknown): Scrinium<any>[] {
        let value = result;
        if (handler.failable) {
            const outcome = result as { ok: boolean; value?: unknown; error?: unknown };
            if (!outcome.ok) { return [this.frame("error", outcome.error)]; }
            value = outcome.value;
        }
        const done = this.frame("done", null);
        return handler.reply ? [this.itemFrame(this.duplicate(value), handler.replyIsFloat), done] : [done];
    }
    private cursorFrame(handler: routes.Handler, step: IteratorResult<unknown, unknown>): Scrinium<any> {
        if (!step.done) { return this.itemFrame(this.duplicate(step.value), handler.replyIsFloat); }
        const outcome = step.value as { ok?: boolean; error?: unknown } | null | undefined;
        const frame = handler.failable && outcome !== null && outcome !== undefined && outcome.ok === false
            ? this.frame("error", outcome.error)
            : this.frame("done", null);
        this.completeProducer(frame);
        return frame;
    }
    private shift(): Scrinium<any> | null {
        const queued = this.inbound.shift();
        if (queued !== undefined) { return queued; }
        if (this.pull !== null) { return this.pull(); }
        if (this.pullAsync !== null) { throw new Error(`TypeScript cannot synchronously read async handler route ${this.route}`); } // Internal invariant: fails natively because the target cannot synchronously read an async handler route.
        return null;
    }
    private admit<T>(frame: Scrinium<any>): Scrinium<T> | null {
        switch (frame.status.tag) {
            case "item":
            case "byte":
            case "bulk":
                return frame as Scrinium<T>;
            case "done":
            case "error":
            case "cancel":
                this.finish(frame.status, frame.data);
                return null;
            default:
                throw raise("inbound request frame is invalid", 70); // 70: ProgramLogic
        }
    }
    private finish(terminal: Status, data: unknown = null): void {
        if (this.inboundTerminal !== null) { return; }
        this.inboundTerminal = terminal;
        if (terminal.tag === "error") { this.inboundError = data; }
        this.release();
        this.pull = null;
        this.pullAsync = null;
    }
    private release(): void {
        this.state = "finished";
        __faberReleaseSermo(this.lifecycle);
    }
    close(): boolean {
        if (this.lifecycle.closed) { return false; }
        this.lifecycle.closed = true;
        Sermo.finalizers?.unregister(this.callerToken);
        try {
            if (this.inboundTerminal === null) {
                this.inbound.length = 0;
                if (this.producerTerminal === null) {
                    this.lifecycle.cancelled = true;
                    const task = this.lifecycle.task as { return?: (value?: unknown) => unknown } | null;
                    if (task !== null && typeof task.return === "function") { void task.return(undefined); }
                    this.finish(status("cancel"));
                } else {
                    this.finish(this.producerTerminal, this.producerData);
                }
            }
            if (this.inboundTerminal?.tag === "error") {
                throw raise(String(this.inboundError), 70); // 70: ProgramLogic
            }
            return true;
        } finally {
            this.pull = null;
            this.pullAsync = null;
            this.release();
        }
    }
    cancel(): Status {
        if (this.inboundTerminal !== null) { return this.inboundTerminal; }
        this.lifecycle.cancelled = true;
        const task = this.lifecycle.task as { return?: (value?: unknown) => unknown } | null;
        if (task !== null && typeof task.return === "function") { void task.return(undefined); }
        const terminal: Status = status("cancel");
        this.finish(terminal);
        return terminal;
    }
    meus<T>(): Meus<T> {
        return new Meus<T>(this);
    }
    tuus<T>(): Tuus<T> {
        return new Tuus<T>(this);
    }
    pushOutgoing<T>(value: T): void {
        if (this.outgoingClosed) { throw raise("send half-stream is closed", 70); } // 70: ProgramLogic
        this.outgoing.push(new Scrinium<T>({ status: status("item"), data: value }));
        if (this.route === "runtime:echo" && this.tier === "builtin" && this.inboundTerminal === null) {
            const doneIndex = this.inbound.findIndex((entry) => entry.status.tag === "done");
            const echoed = this.itemFrame(value, false);
            if (doneIndex >= 0) {
                this.inbound.splice(doneIndex, 0, echoed);
            } else {
                this.inbound.push(echoed);
            }
        }
    }
    finishOutgoing(): void {
        if (this.outgoingClosed) { return; }
        this.outgoing.push(new Scrinium<any>({ status: status("done"), data: null }));
        this.outgoingClosed = true;
    }
    flushOutgoing(): void {
        if (this.outgoingClosed) { throw raise("channel flush after closed send half", 70); } // 70: ProgramLogic
    }
    nextInbound<T>(): Scrinium<T> | null {
        while (this.inboundTerminal === null) {
            const frame = this.shift();
            if (frame === null) { return null; }
            const admitted = this.admit<T>(frame);
            if (admitted !== null) { return admitted; }
        }
        return null;
    }
    async nextInboundAsync<T>(): Promise<Scrinium<T> | null> {
        while (this.inboundTerminal === null) {
            const frame = this.inbound.length === 0 && this.pullAsync !== null ? await this.pullAsync() : this.shift();
            if (frame === null) { return null; }
            const admitted = this.admit<T>(frame);
            if (admitted !== null) { return admitted; }
        }
        return null;
    }
    cursor<T>(): Iterable<Scrinium<T>> & AsyncIterable<Scrinium<T>> {
        return {
            [Symbol.iterator]: (): Iterator<Scrinium<T>> => ({
                next: (): IteratorResult<Scrinium<T>> => {
                    const frame = this.nextInbound<T>();
                    return frame === null ? { done: true, value: undefined } : { done: false, value: frame };
                },
            }),
            [Symbol.asyncIterator]: (): AsyncIterator<Scrinium<T>> => ({
                next: async (): Promise<IteratorResult<Scrinium<T>>> => {
                    const frame = await this.nextInboundAsync<T>();
                    return frame === null ? { done: true, value: undefined } : { done: false, value: frame };
                },
            }),
        };
    }
    drain(): void {
        const terminal = this.finishInbound();
        if (terminal.tag === "error") { throw raise("channel materialization terminal error", 70); } // 70: ProgramLogic (sermo)
        if (terminal.tag === "cancel") { throw raise("channel materialization cancelled", 70); } // 70: ProgramLogic (sermo)
    }
    finishInbound(): Status {
        while (this.inboundTerminal === null) {
            const frame = this.shift();
            if (frame === null) {
                this.finish(this.producerTerminal ?? status("done"), this.producerData);
                break;
            }
            this.admit(frame);
        }
        return this.inboundTerminal ?? status("done");
    }
    materializeValor<T = any>(fallback?: T): T {
        return this.materialize((frames) => (frames.length === 0 ? null : frames[0].data) as T, fallback);
    }
    materializeTextus(fallback?: string): string {
        return this.materialize((frames) => { if (frames.some((frame) => frame.status.tag !== "item")) { throw raise("channel text materialization requires item frames", 70); } return frames.map((frame) => String(frame.data)).join(""); }, fallback); // 70: ProgramLogic (sermo)
    }
    materializeNumber(fallback?: number): number {
        return this.materialize((frames) => { if (frames.length !== 1 || frames[0].status.tag !== "item") { throw raise("channel integer materialization requires one item frame", 70); } const n = Number(frames[0].data); if (Number.isNaN(n)) { throw raise("channel integer materialization failed", 70); } return n; }, fallback); // 70: ProgramLogic (sermo) // 70: ProgramLogic (sermo)
    }
    materializeInteger(lo: bigint, hi: bigint, fallback?: number | bigint): number | bigint {
        return this.materialize((frames) => {
            if (frames.length !== 1 || frames[0].status.tag !== "item") {
                throw raise("channel integer materialization requires one item frame", 70); // 70: ProgramLogic (sermo)
            }
            const frame = frames[0];
            let data: unknown = frame.data;
            let isFloat = floatItems.has(frame);
            // A dynamic scalar can carry the source kind when the JS carrier cannot.
            // Read it here, leaving the public frame and its payload untouched.
            if (data !== null && typeof data === "object") {
                const { __faberValorTag: tag, __faberValorPayload: payload } = data as {
                    __faberValorTag?: unknown; __faberValorPayload?: unknown;
                };
                if ((tag === "Fractus" && typeof payload === "number")
                    || (tag === "Numerus" && (typeof payload === "number" || typeof payload === "bigint"))
                    || (tag === "Textus" && typeof payload === "string")) {
                    data = payload;
                    isFloat = tag === "Fractus";
                }
            }
            const source = typeof data === "string" ? "text"
                : typeof data === "number" && (isFloat || !Number.isInteger(data)) ? "float" : "integer";
            // `$` alone accepts a position before a final line terminator.
            if (typeof data === "string" && !/^[+-]?\d+(?![\s\S])/.test(data)) {
                throw raise("text to integer conversion failed", 65); // 65: Conversion
            }
            if (typeof data === "number" && !Number.isFinite(data)) {
                throw raise("float to integer conversion out of range", 65); // 65: Conversion
            }
            const value = typeof data === "bigint" || typeof data === "string" ? BigInt(data)
                : BigInt(Math.trunc(Number(data)));
            if (value < lo || value > hi) {
                throw raise(source === "text" ? "text to integer conversion out of range"
                    : source === "float" ? "float to integer conversion out of range"
                    : "integer conversion out of range", 65); // 65: Conversion
            }
            return value >= -9007199254740991n && value <= 9007199254740991n ? Number(value) : value;
        }, fallback);
    }
    materializeBoolean(fallback?: boolean): boolean {
        return this.materialize((frames) => { if (frames.length !== 1 || frames[0].status.tag !== "item") { throw raise("channel boolean materialization requires one item frame", 70); } return Boolean(frames[0].data); }, fallback); // 70: ProgramLogic (sermo)
    }
    materializeOcteti(fallback?: number[]): number[] {
        return this.materialize((frames) => frames.flatMap((frame) => Array.isArray(frame.data) || frame.data instanceof Uint8Array ? Array.from(frame.data, Number) : Array.from(String(frame.data), (ch) => ch.charCodeAt(0))), fallback);
    }
    materializeInstans<T>(parse: (value: unknown) => T, fallback?: T): T {
        return this.materialize((frames) => { if (frames.length !== 1 || frames[0].status.tag !== "item") { throw raise("channel instant materialization requires one item frame", 70); } return parse(frames[0].data); }, fallback); // 70: ProgramLogic (sermo)
    }
    materializeList<T>(convert: (value: any) => T, fallback?: T[]): T[] {
        return this.materialize((frames) => {
            if (frames.some((frame) => frame.status.tag !== "item")) { throw raise("channel list materialization requires item frames", 70); }
            if (this.tier === "builtin" && frames.length === 1 && Array.isArray(frames[0].data)) {
                return frames[0].data.map((item: any) => convert(item));
            }
            return frames.map((frame) => convert(frame.data));
        }, fallback); // 70: ProgramLogic (sermo)
    }
    private materialize<T>(convert: (frames: Scrinium<any>[]) => T, fallback?: T): T {
        try {
            return convert(this.readInboundFrames());
        } catch (_err) {
            if (fallback !== undefined) { return fallback; }
            throw _err;
        }
    }
    private readInboundFrames(): Scrinium<any>[] {
        const frames: Scrinium<any>[] = [];
        while (this.inboundTerminal === null) {
            const frame = this.shift();
            if (frame === null) {
                this.finish(this.producerTerminal ?? status("done"), this.producerData);
                break;
            }
            switch (frame.status.tag) {
                case "item":
                case "byte":
                case "bulk":
                    frames.push(frame);
                    break;
                case "done":
                    this.finish(frame.status, frame.data);
                    break;
                case "error":
                    this.finish(frame.status, frame.data);
                    throw new SermoFrameFault(frame.data);
                case "cancel":
                    this.finish(frame.status, frame.data);
                    throw raise("channel materialization cancelled", 70); // 70: ProgramLogic (sermo)
                default:
                    throw raise("inbound request frame is invalid", 70); // 70: ProgramLogic
            }
        }
        return frames;
    }
}
