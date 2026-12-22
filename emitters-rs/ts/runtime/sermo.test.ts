import assert from "node:assert/strict";
import test from "node:test";
import { display, sermo, routes, valor } from "./index.ts";

const duplicate = <T>(value: T): T => structuredClone(value);
const open = (route: string, opener?: unknown) => sermo.Sermo.open(route, opener, duplicate);
function register(route: string, handler: routes.Handler): void {
    routes.table().set(route, handler);
}

test("entry exports channel status singletons", () => {
    assert.equal(sermo.Error.tag, "error");
    assert.equal(sermo.Done.tag, "done");
});

test("invalid process exit code is a classified logic trap", () => {
    assert.throws(() => open("processus:exi", 1.5), {
        message: "processus:exi code must be an integer",
        __faberTrap: true, __faberClass: 70, __faberAbortLine: false,
    });
});

test("echo uses runtime frame and directional carriers, completing and closing once", async () => {
    const conversation = open("runtime:echo", "hello");
    const inbound = conversation.tuus<string>();
    assert.ok(inbound instanceof sermo.Tuus);
    const frame = inbound.accipe()!;
    assert.ok(frame instanceof sermo.Scrinium);
    assert.equal(frame.data, "hello");
    assert.equal(frame.call, "runtime:echo");
    assert.equal(inbound.accipe(), null);
    assert.equal(conversation.state, "finished");
    assert.equal(await conversation.close(), true);
    assert.equal(await conversation.close(), false);
    const outgoing = conversation.meus<number>();
    assert.ok(outgoing instanceof sermo.Meus);
    outgoing.sink(1);
    outgoing.flush();
    assert.deepEqual(outgoing.fini(), { tag: "done" });
    assert.throws(() => outgoing.flush(), {
        message: "channel flush after closed send half",
        __faberTrap: true, __faberClass: 70, __faberAbortLine: false,
    });
    assert.throws(() => outgoing.sink(2), /send half-stream is closed/);
});

test("native console routes use the TypeScript host and preserve partial plus byte writes", () => {
    const realProcess = globalThis.process;
    const chunks: Uint8Array[] = [];
    const fakeProcess: any = Object.create(realProcess);
    Object.defineProperty(fakeProcess, "stdout", {
        value: {
            write: (chunk: string | Uint8Array) => {
                chunks.push(typeof chunk === "string" ? new TextEncoder().encode(chunk) : new Uint8Array(chunk));
            },
        },
        configurable: true,
    });
    globalThis.process = fakeProcess;
    try {
        const partial = open("consolum:dic", "salve");
        assert.equal(partial.tier, "builtin");
        assert.equal(partial.nextInbound(), null);
        partial.close();

        const newline = open("consolum:funde", [10]);
        assert.equal(newline.nextInbound(), null);
        newline.close();
        assert.equal(new TextDecoder().decode(Buffer.concat(chunks.map((chunk) => Buffer.from(chunk)))), "salve\n");
    } finally {
        globalThis.process = realProcess;
    }
});

test("a status value prints with the runner's status.<tag> name", () => {
    const conversation = open("runtime:echo", "hello");
    assert.equal(display.value(conversation.meus<string>().fini()), "status.done");
    const frame = conversation.tuus<string>().accipe()!;
    assert.equal(display.value(frame.status), "status.item");
});

test("tier one precedes builtins and copies opener and reply", () => {
    let input: { count: number };
    register("runtime:echo", { kind: "sync", reply: true, failable: false, run: (value) => {
        input = value;
        value.count += 1;
        return value;
    } });
    try {
        const original = { count: 1 };
        const conversation = open("runtime:echo", original);
        assert.equal(conversation.tier, "static");
        const result = conversation.materializeValor<{ count: number }>();
        assert.deepEqual(original, { count: 1 });
        assert.deepEqual(result, { count: 2 });
        assert.notEqual(result, input!);
    } finally {
        routes.table().delete("runtime:echo");
    }
});

test("unsupported routes fail closed and device stubs complete", () => {
    assert.throws(() => open("test:missing"), /unsupported TypeScript channel route/);
    assert.deepEqual(open("gpu:stub").finishInbound(), { tag: "done" });
    assert.deepEqual(open("cuda:stub").finishInbound(), { tag: "done" });
});

test("lazy cursors duplicate items, interleave with producer and cancel once", async () => {
    let steps = 0;
    let releases = 0;
    const item = { n: 1 };
    register("test:cursor", { kind: "cursor", reply: true, failable: false, run: function* () {
        try { steps += 1; yield item; steps += 1; yield item; }
        finally { releases += 1; }
    } });
    const conversation = open("test:cursor");
    assert.equal(steps, 0);
    const frame = conversation.nextInbound<{ n: number }>()!;
    assert.equal(steps, 1);
    assert.notEqual(frame.data, item);
    assert.deepEqual(conversation.cancel(), { tag: "cancel" });
    assert.equal(releases, 1);
    await conversation.close();
    assert.equal(releases, 1);
});

test("cursor completion releases at producer completion, close stays idempotent", async () => {
    let releases = 0;
    register("test:complete", { kind: "cursor", reply: true, failable: false, run: function* () {
        try { yield 1; } finally { releases += 1; }
    } });
    const conversation = open("test:complete");
    assert.deepEqual(conversation.tuus<number>().exhauri(), [1]);
    assert.equal(releases, 1);
    assert.equal(conversation.state, "finished");
    assert.equal(await conversation.close(), true);
    assert.equal(await conversation.close(), false);
    assert.equal(releases, 1);
});

test("sync and cursor failable returns become error terminals", async () => {
    register("test:error", { kind: "sync", reply: true, failable: true, run: () => ({ ok: false, error: "bad" }) });
    const sync = open("test:error");
    assert.throws(() => sync.materializeValor(), /bad/);
    assert.throws(() => sync.close(), /bad/);
    assert.equal(await sync.close(), false);
    register("test:cursor-error", { kind: "cursor", reply: true, failable: true, run: function* () {
        yield 1;
        return { ok: false, error: "cursor bad" };
    } });
    const cursor = open("test:cursor-error");
    assert.equal(cursor.nextInbound<number>()!.data, 1);
    assert.equal(cursor.nextInbound(), null);
    assert.throws(() => cursor.close(), /cursor bad/);
});

test("materialized frame failures preserve the kind/path conversion record", () => {
    register("test:leaf-fault", { kind: "sync", reply: true, failable: true, run: () => ({
        ok: false,
        error: { kind: "NotFound", path: "/missing" },
    }) });
    try {
        assert.throws(
            () => open("test:leaf-fault").materializeTextus(),
            (err: unknown) => {
                assert.deepEqual(sermo.faultRecord(err), { kind: "NotFound", path: "/missing" });
                return true;
            },
        );
        assert.deepEqual(sermo.faultRecord(new Error("thrown text")), { kind: "", path: "" });
    } finally {
        routes.table().delete("test:leaf-fault");
    }
});

test("successful failable replies unwrap and void replies send done only", () => {
    register("test:ok", { kind: "sync", reply: true, failable: true, run: () => ({ ok: true, value: 42 }) });
    assert.equal(open("test:ok").materializeNumber(), 42);
    register("test:void", { kind: "sync", reply: false, failable: false, run: () => 42 });
    assert.equal(open("test:void").nextInbound(), null);
});

test("async handlers reject sync reads and admit async replies", async () => {
    register("test:async", { kind: "async", reply: true, failable: false, run: async () => "async" });
    const conversation = open("test:async");
    assert.throws(() => conversation.nextInbound(), /cannot synchronously read async handler/);
    assert.equal((await conversation.nextInboundAsync<string>())!.data, "async");
    assert.equal(await conversation.nextInboundAsync(), null);
    assert.equal(await conversation.close(), true);
});

test("async cursor close keeps the synchronous signature and releases independently", async () => {
    let releases = 0;
    register("test:async-cursor", { kind: "async-cursor", reply: true, failable: false, run: async function* () {
        try { yield 1; yield 2; } finally { releases += 1; }
    } });
    const conversation = open("test:async-cursor");
    assert.equal((await conversation.nextInboundAsync<number>())!.data, 1);
    assert.equal(conversation.close(), true);
    assert.equal(conversation.state, "finished");
    assert.equal(conversation.close(), false);
    await new Promise<void>((resolve) => setImmediate(resolve));
    assert.equal(releases, 1);
});

test("materialization keeps fallbacks and delegates instant parsing without an inline dependency", () => {
    assert.equal(open("runtime:echo", "12").materializeInstans((value) => Number(value)), 12);
    assert.equal(open("runtime:echo", "nope").materializeInstans(() => { throw Error("bad"); }, 7), 7);
    assert.equal(open("runtime:echo", "nope").materializeNumber(8), 8);
});

test("last-reference finalization cancels task with independent lifecycle state", async () => {
    const NativeRegistry = globalThis.FinalizationRegistry;
    let cleanup: (state: any) => void;
    const held: any[] = [];
    const targets: object[] = [];
    class Registry {
        constructor(callback: (state: any) => void) { cleanup = callback; }
        register(target: object, state: any): void { targets.push(target); held.push(state); }
        unregister(): void {}
    }
    globalThis.FinalizationRegistry = Registry as any;
    try {
        const fresh = await import(new URL("./sermo.ts?finalization-test", import.meta.url).href);
        let released = 0;
        register("test:abandon", { kind: "cursor", reply: true, failable: false, run: function* () {
            try { yield 1; } finally { released += 1; }
        } });
        const conversation = fresh.Sermo.open("test:abandon", undefined, duplicate);
        conversation.nextInbound();
        assert.notEqual(targets[0], conversation);
        assert.deepEqual(Object.keys(held[0]).sort(), ["cancelled", "closed", "released", "task"]);
        cleanup!(held[0]);
        cleanup!(held[0]);
        assert.equal(released, 1);
        assert.equal(held[0].task, null);
        assert.equal(held[0].released, true);
        assert.equal(held[0].closed, true);
    } finally {
        globalThis.FinalizationRegistry = NativeRegistry;
    }
});

// Synchronous close is the compiler's semantic signature (radix 49fbee5f8).
test("close throws synchronous cleanup failures but still releases once", () => {
    let releases = 0;
    register("test:cleanup-error", { kind: "cursor", reply: true, failable: false, run: function* () {
        try { yield 1; } finally { releases += 1; throw new Error("cleanup rejected"); }
    } });
    const conversation = open("test:cleanup-error");
    conversation.nextInbound();
    assert.throws(() => conversation.close(), /cleanup rejected/);
    assert.equal(conversation.state, "finished");
    assert.equal(conversation.close(), false);
    assert.equal(releases, 1);
});

test("integer materialization preserves the split carrier and wide fallbacks", () => {
    const lo = -(1n << 63n), hi = (1n << 64n) - 1n;
    assert.equal(open("runtime:echo", "9007199254740993").materializeInteger(lo, hi), 9007199254740993n);
    assert.equal(open("runtime:echo", 7n).materializeInteger(lo, hi), 7);
    assert.equal(open("runtime:echo", "invalid").materializeInteger(lo, hi, 9007199254740993n), 9007199254740993n);
    assert.equal(open("runtime:echo", "18446744073709551616").materializeInteger(lo, hi, 4), 4);
});


test("integer materialization classifies scalar failures and preserves recovery", () => {
    const cases: Array<[unknown, bigint, bigint, string]> = [
        [128.5, -128n, 127n, "float to integer conversion out of range"],
        [-1.5, 0n, 255n, "float to integer conversion out of range"],
        [128n, -128n, 127n, "integer conversion out of range"],
        ["256", 0n, 255n, "text to integer conversion out of range"],
        ["not an integer", -128n, 127n, "text to integer conversion failed"],
        ["12\n", -128n, 127n, "text to integer conversion failed"],
        ["12\r\n", -128n, 127n, "text to integer conversion failed"],
        ["12\u2028", -128n, 127n, "text to integer conversion failed"],
        ["12\u2029", -128n, 127n, "text to integer conversion failed"],
        [Infinity, -128n, 127n, "float to integer conversion out of range"],
        [NaN, -128n, 127n, "float to integer conversion out of range"],
        ["9223372036854775808", -(1n << 63n), (1n << 63n) - 1n, "text to integer conversion out of range"],
    ];
    for (const [value, lo, hi, message] of cases) {
        assert.throws(() => open("runtime:echo", value).materializeInteger(lo, hi), {
            message, __faberTrap: true, __faberClass: 65, __faberAbortLine: false,
        });
        assert.equal(open("runtime:echo", value).materializeInteger(lo, hi, 42), 42);
    }
    assert.equal(open("runtime:echo", 127.5).materializeInteger(-128n, 127n), 127);
    assert.equal(open("runtime:echo", -128.5).materializeInteger(-128n, 127n), -128);
    assert.equal(open("runtime:echo", -0.5).materializeInteger(0n, 255n), 0);
    assert.equal(open("runtime:echo", "255").materializeInteger(0n, 255n), 255);
});


test("echo preserves integral float identity without changing its payload", () => {
    const echo = (value: number) => sermo.Sermo.open("runtime:echo", value, duplicate, true);
    assert.throws(() => echo(128).materializeInteger(-128n, 127n), {
        message: "float to integer conversion out of range", __faberTrap: true, __faberClass: 65,
    });
    assert.equal(echo(128).materializeInteger(-128n, 127n, 42), 42);
    assert.equal(echo(127).materializeInteger(-128n, 127n), 127);
    assert.equal(echo(128).tuus<number>().accipe()!.data, 128);
    register("test:float-opener-integer-reply", { kind: "cursor", reply: true, failable: false, run: function* () {
        yield 128;
    } });
    assert.throws(() => sermo.Sermo.open("test:float-opener-integer-reply", 1, duplicate, true)
        .materializeInteger(-128n, 127n), {
        message: "integer conversion out of range", __faberClass: 65,
    });
});

test("integer materialization keeps frame and native failures distinct", () => {
    register("test:two-integers", { kind: "cursor", reply: true, failable: false, run: function* () {
        yield 1; yield 2;
    } });
    assert.throws(() => open("test:two-integers").materializeInteger(-128n, 127n), {
        message: "channel integer materialization requires one item frame", __faberClass: 70,
    });
    register("test:native-number-failure", { kind: "cursor", reply: true, failable: false, run: function* () {
        yield Symbol("host");
    } });
    assert.throws(() => sermo.Sermo.open("test:native-number-failure", undefined, (v) => v)
        .materializeInteger(-128n, 127n), (error: any) => error instanceof TypeError && error.__faberTrap !== true);
});

test("typed replies keep integral float identity on scalar and cursor frames", () => {
    register("test:float-scalar", { kind: "sync", reply: true, replyIsFloat: true, failable: true,
        run: (value) => ({ ok: true, value }) });
    register("test:float-cursor", { kind: "cursor", reply: true, replyIsFloat: true, failable: false,
        run: function* (value) { yield value; } });
    for (const route of ["test:float-scalar", "test:float-cursor"]) {
        assert.throws(() => open(route, 256).materializeInteger(0n, 255n), {
            message: "float to integer conversion out of range", __faberTrap: true, __faberClass: 65,
        });
        assert.equal(open(route, 256).materializeInteger(0n, 255n, 42), 42);
        assert.equal(open(route, 255).materializeInteger(0n, 255n), 255);
        assert.equal(open(route, 256).tuus<number>().accipe()!.data, 256);
    }
});

test("dynamic reply tags distinguish scalar kinds without changing frame data", () => {
    for (const [tag, payload, message] of [
        ["Fractus", 128, "float to integer conversion out of range"],
        ["Numerus", 128n, "integer conversion out of range"],
        ["Textus", "128", "text to integer conversion out of range"],
    ] as const) {
        const data = valor.box(tag, payload);
        assert.throws(() => open("runtime:echo", data).materializeInteger(-128n, 127n), {
            message, __faberTrap: true, __faberClass: 65,
        });
        assert.equal(open("runtime:echo", data).materializeInteger(-128n, 127n, 42), 42);
        assert.equal(open("runtime:echo", data).tuus().accipe()!.data, data);
    }
    assert.equal(open("runtime:echo", valor.box("Fractus", 127))
        .materializeInteger(-128n, 127n), 127);
});

test("runtime:echo delivers outbound sink frames after the opener", () => {
    const conversation = open("runtime:echo", "salve");
    const outgoing = conversation.meus<string>();
    outgoing.sink("ping");
    assert.deepEqual(outgoing.fini(), { tag: "done" });
    const received = Array.from(conversation.tuus<string>().cursor(), (frame) => frame.data);
    assert.deepEqual(received, ["salve", "ping"]);
});
