import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';

assert.equal(process.argv.length, 3, 'usage: node host.mjs <module.wasm>');
const strings = new Map();
let next = 1;
const put = (s) => { const id = next++; strings.set(id, s); return id; };
const get = (id) => { assert.ok(strings.has(id), `unknown text handle ${id}`); return strings.get(id); };
let instance;
let displayCalls = 0;
const imports = { faber_rt_v1: {
  __faber_rt_v1_text_from_mem(ptr, len) {
    assert.ok(instance, 'memory must exist before host calls');
    assert.ok(ptr >= 0 && len >= 0 && ptr + len <= instance.exports.memory.buffer.byteLength);
    return put(new TextDecoder('utf-8', { fatal: true }).decode(new Uint8Array(instance.exports.memory.buffer, ptr, len)));
  },
  __faber_rt_v1_trap(message) { throw new Error(get(message)); },
  __faber_rt_v1_route_call_text(route, kind, bits) {
    assert.equal(get(route), "@example/events:host");
    assert.equal(kind, 4);
    return put("host:" + get(Number(bits)));
  },
  __faber_rt_v1_text_parse_integer(h) { return BigInt(get(h)); },
  __faber_rt_v1_text_parse_float(h) { return Number(get(h)); },
  __faber_rt_v1_text_from_i64(n) { return put(n.toString()); },
  __faber_rt_v1_text_from_f64(n) { return put(n.toString()); },
  __faber_rt_v1_text_from_bool(n) { return put(n ? "true" : "false"); },
  __faber_rt_v1_text_eq(a, b) { return Number(get(a) === get(b)); },
  __faber_rt_v1_text_concat(a, b) { return put(get(a) + get(b)); },
  __faber_rt_v1_set_display_tokens(...handles) {
    assert.equal(handles.length, 4);
    assert.deepEqual(handles.map(get), ['true', 'false', 'none', 'tuple']);
    displayCalls++;
  },
} };
({ instance } = await WebAssembly.instantiate(await readFile(process.argv[2]), imports));
assert.equal(typeof instance.exports.main, 'function');
assert.equal(typeof instance.exports.incipit, 'function');
assert.equal(typeof instance.exports.__faber_answer, 'function');
instance.exports.main();
instance.exports.incipit();
assert.ok(displayCalls >= 1, 'entry initializes display tokens');
const answer = (route, payload) => get(instance.exports.__faber_answer(put(route), put(payload)));
for (const route of ['demo:hello', '@example/events:hello']) {
  assert.equal(answer(route, ''), 'Hello ');
  assert.equal(answer(route, '世界 👋'), 'Hello 世界 👋');
}
for (const route of ['demo:echo', '@example/events:echo']) {
  assert.equal(answer(route, ''), '');
  assert.equal(answer(route, 'héllo 世界'), 'héllo 世界');
}
assert.equal(instance.exports.__faber_answer(put('demo:missing'), put('payload')), -1);
assert.equal(instance.exports.__faber_answer(put(''), put('payload')), -1);
assert.equal(answer("demo:forward", "世界"), "世界");
assert.equal(answer("demo:outbound", "hello"), "host:hello");
assert.equal(answer("demo:number", "-9007199254740993"), "-9007199254740993");
assert.equal(answer("demo:floating", "3.125"), "3.125");
assert.equal(answer("demo:yes", ""), "true");
assert.equal(answer("demo:notify", "anything"), "");
console.log('wasm32 sermo host regression passed');
