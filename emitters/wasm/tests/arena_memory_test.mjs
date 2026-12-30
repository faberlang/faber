#!/usr/bin/env node
// Comprehensive Wasm `arena` memory-reclamation and promotion test suite.
// Verifies deterministic handle/text table reclamation (GC-independent) across:
//   - scalar returns (O(1) handles & texts across 200 iterations)
//   - string returns (newly allocated + pre-existing parent strings)
//   - nested structs/classes with string, bool, int, float, list<string>, list<bool>,
//     map<string, string>, set<string>, and optional fields (plus parent-owned inputs)
//   - void arena functions (explicit return and fallthrough)
//   - readonly arena class methods
//   - nested arena calls (outer arena calling inner arena in a loop)
//   - failable arena functions throwing dynamic strings and Fault structs
//   - internal do/catch inside an arena function
//   - wide (i128) and inf returns
//   - uncaught trap unwinding in withSession
//   - redact-style quadratic scratch string workload inside arena
import assert from "node:assert/strict";
import {
  compileFaberToWasm,
  instantiateWithCounters,
} from "./host_counters.mjs";

const ARENA_TEST_SOURCE = `+++ toml
locale = "en"

+++ faber
class ScratchItem {
    let signed id
    let string label
    let bool active
}

class Summary {
    let signed total
    let f64 ratio
    let bool flag_true
    let bool flag_false
    let string headline
    let list<string> tags
    let list<bool> bits
    let map<string, string> meta
    let set<string> uniq
    let string ∪ none note_some
    let string ∪ none note_none
    let ScratchItem item
}

class FaultDetail {
    let signed code
    let string message
    let bool retryable
}

class Scorer {
    let signed bias

    fn format_score(signed n) readonly arena → string {
        mut list<string> scratch ← []
        for exclusive 12 let i {
            scratch.append("tmp_§_§"(n, i))
        }
        mut string acc ← ""
        for exclusive 12 let i {
            acc ← "§§,"(acc, scratch[i])
        }
        return "sc:§:§"(self.bias + n, acc.length())
    }
}

@ public
fn scalar_scratch(signed seed) arena → signed {
    mut list<signed> nums ← []
    mut map<string, signed> counts ← {}
    for exclusive 20 let i {
        let string k ← "k_§_§"(seed, i)
        nums.append(seed + i)
        counts[k] ← seed + i
    }
    let ScratchItem tmp ← ScratchItem {
        id ← seed,
        label ← "lbl_§"(seed),
        active ← true
    }
    return tmp.id + nums[0] + nums[19] + (counts.get("k_§_0"(seed)) ⁇ 0)
}

@ public
fn run_scalar_loop(signed iters) → signed {
    mut signed sum ← 0
    for exclusive iters let i {
        sum ← sum + scalar_scratch(i)
    }
    return sum
}

@ public
fn build_string_arena(signed seed) arena → string {
    mut string noisy ← ""
    for exclusive 30 let i {
        noisy ← noisy + "seg_§_§;"(seed, i)
    }
    return "ok:§:§"(seed, noisy.length())
}

@ public
fn return_parent_string_arena(string parent_str, signed seed) arena → string {
    mut string noisy ← ""
    for exclusive 20 let i {
        noisy ← noisy + "junk_§_§"(seed, i)
    }
    if noisy.length() ≻ 0 {
        return parent_str
    }
    return "unreachable"
}

@ public
fn build_complex_summary(signed seed, list<string> parent_tags) arena → Summary {
    # Allocate lots of scratch that must be reclaimed on return.
    mut list<ScratchItem> junk ← []
    mut map<string, signed> junk_map ← {}
    for exclusive 25 let i {
        let string s ← "discard_§_§"(seed, i)
        junk.append(ScratchItem { id ← i, label ← s, active ← (i % 2 ≡ 0) })
        junk_map[s] ← i
    }

    mut list<string> tags ← ["a_§"(seed), "b_§"(seed)]
    if parent_tags.length() ≻ 0 {
        tags.append(parent_tags[0])
    }
    let list<bool> bits ← [true, false, true]
    mut map<string, string> meta ← {}
    meta["k1_§"(seed)] ← "v1_§"(seed)
    meta["k2"] ← "v2_§"(seed)
    mut set<string> uniq ← empty
    uniq.add("u1_§"(seed))
    uniq.add("u2_§"(seed))

    return Summary {
        total ← seed + junk.length() + junk_map.length(),
        ratio ← 2.5,
        flag_true ← true,
        flag_false ← false,
        headline ← "head_§"(seed),
        tags ← tags,
        bits ← bits,
        meta ← meta,
        uniq ← uniq,
        note_some ← "note_§"(seed),
        note_none ← null,
        item ← ScratchItem { id ← seed * 3, label ← "inner_§"(seed), active ← true }
    }
}

@ public
fn verify_complex_summary(signed seed) → signed {
    let list<string> ptags ← ["parent_tag"]
    let Summary s ← build_complex_summary(seed, ptags)
    assert s.total ≡ seed + 50
    assert s.ratio ≡ 2.5
    assert s.flag_true ≡ true
    assert s.flag_false ≡ false
    assert s.headline ≡ "head_§"(seed)
    assert s.tags.length() ≡ 3
    assert s.tags[0] ≡ "a_§"(seed)
    assert s.tags[1] ≡ "b_§"(seed)
    assert s.tags[2] ≡ "parent_tag"
    assert s.bits.length() ≡ 3
    assert s.bits[0] ≡ true
    assert s.bits[1] ≡ false
    assert s.bits[2] ≡ true
    assert (s.meta.get("k1_§"(seed)) ⁇ "") ≡ "v1_§"(seed)
    assert (s.meta.get("k2") ⁇ "") ≡ "v2_§"(seed)
    assert "u1_§"(seed) ∈ s.uniq
    assert "u2_§"(seed) ∈ s.uniq
    assert (s.note_some ⁇ "") ≡ "note_§"(seed)
    assert s.note_none ⊨ none
    assert s.item.id ≡ seed * 3
    assert s.item.label ≡ "inner_§"(seed)
    assert s.item.active ≡ true
    assert ptags[0] ≡ "parent_tag"
    return s.total
}

@ public
fn void_arena_fallthrough(signed seed) arena → void {
    mut list<string> tmp ← []
    for exclusive 20 let i {
        tmp.append("void_ft_§_§"(seed, i))
    }
    assert tmp.length() ≡ 20
}

@ public
fn void_arena_early_return(signed seed) arena → void {
    mut list<string> tmp ← []
    for exclusive 20 let i {
        tmp.append("void_er_§_§"(seed, i))
        if i ≡ 10 then return
    }
}

@ public
fn run_void_arenas(signed iters) → signed {
    for exclusive iters let i {
        void_arena_fallthrough(i)
        void_arena_early_return(i)
    }
    return iters
}

@ public
fn run_method_arena(signed iters) → signed {
    let Scorer sc ← Scorer { bias ← 10 }
    mut signed acc ← 0
    for exclusive iters let i {
        let string r ← sc.format_score(i)
        assert r.starts_with("sc:§:"(10 + i))
        acc ← acc + r.length()
    }
    return acc
}

fn inner_arena(signed a, signed b) arena → ScratchItem {
    mut string junk ← ""
    for exclusive 10 let i {
        junk ← junk + "in_§_§_§"(a, b, i)
    }
    return ScratchItem {
        id ← a * 100 + b + junk.length() - junk.length(),
        label ← "nested_§_§"(a, b),
        active ← (b % 2 ≡ 0)
    }
}

@ public
fn outer_arena(signed round) arena → string {
    mut list<ScratchItem> items ← []
    for exclusive 15 let j {
        items.append(inner_arena(round, j))
    }
    return "§:§:§"(items[0].label, items[14].label, items[14].active)
}

@ public
fn run_nested_arena(signed rounds) → signed {
    mut signed total ← 0
    for exclusive rounds let r {
        let string res ← outer_arena(r)
        assert res ≡ "nested_§_0:nested_§_14:true"(r, r)
        total ← total + res.length()
    }
    return total
}

fn failing_text_arena(signed seed, bool fail) arena → string ⇥ string {
    mut list<string> tmp ← []
    for exclusive 20 let i {
        tmp.append("ft_§_§"(seed, i))
    }
    if fail {
        throw "boom_§_§"(seed, tmp.length())
    }
    return "ok_§"(seed)
}

fn failing_struct_arena(signed seed) arena → signed ⇥ FaultDetail {
    mut list<string> tmp ← []
    for exclusive 20 let i {
        tmp.append("fs_§_§"(seed, i))
    }
    throw FaultDetail {
        code ← 500 + seed,
        message ← "fault_§_§"(seed, tmp.length()),
        retryable ← (seed % 2 ≡ 0)
    }
}

fn internal_catch_arena(signed seed) arena → string {
    mut string captured ← ""
    do {
        let string v ← failing_text_arena(seed, true)
        captured ← v
    }
    catch err {
        captured ← "caught:§"(err)
    }
    return captured
}

@ public
fn test_arena_errors(signed rounds) → signed {
    mut signed ok_count ← 0
    for exclusive rounds let r {
        do {
            let string ? ← failing_text_arena(r, true)
            assert false
        }
        catch err {
            assert err ≡ "boom_§_20"(r)
            ok_count ← ok_count + 1
        }

        do {
            let signed ? ← failing_struct_arena(r)
            assert false
        }
        catch err {
            assert err.code ≡ 500 + r
            assert err.message ≡ "fault_§_20"(r)
            assert err.retryable ≡ (r % 2 ≡ 0)
            ok_count ← ok_count + 1
        }

        let string ic ← internal_catch_arena(r)
        assert ic ≡ "caught:boom_§_20"(r)
        ok_count ← ok_count + 1
    }
    return ok_count
}

@ public
fn inf_and_wide_arena(signed seed) arena → inf {
    mut list<string> junk ← []
    for exclusive 15 let i {
        junk.append("iw_§_§"(seed, i))
    }
    let inf base ← 1000000000000000000000000000000
    return base + (seed ↦ inf) + (junk.length() ↦ inf)
}

@ public
fn verify_inf_arena(signed rounds) → signed {
    mut signed ok ← 0
    let inf base ← 1000000000000000000000000000000
    for exclusive rounds let r {
        let inf res ← inf_and_wide_arena(r)
        assert res ≡ base + (r ↦ inf) + (15 ↦ inf)
        ok ← ok + 1
    }
    return ok
}

@ public
fn redact_like_pass(signed round) arena → string {
    # Simulates quadratic string concat inside a redact/sanitize pass on a chunk.
    mut string buf ← "["
    for exclusive 60 let i {
        if i ≻ 0 {
            buf ← buf + ","
        }
        buf ← buf + «{"i":§,"r":§,"v":"payload_§_§"}»(i, round, round, i)
    }
    buf ← buf + "]"
    return "sanitized:§:§"(round, buf.length())
}

@ public
fn run_redact_workload(signed rounds) → signed {
    mut signed acc ← 0
    for exclusive rounds let r {
        let string out ← redact_like_pass(r)
        acc ← acc + out.length()
    }
    return acc
}

@ public
fn trap_inside_arena(signed seed) arena → signed {
    mut list<string> junk ← []
    for exclusive 30 let i {
        junk.append("trap_§_§"(seed, i))
    }
    assert junk.length() ≡ 999
    return 0
}

main {}
`;

const wasmBytes = compileFaberToWasm(ARENA_TEST_SOURCE, { prefix: "faber-wasm-arena-test-" });
const inst = instantiateWithCounters(wasmBytes, { label: "arena_test:root", routes: {} });

// 1. Scalar return across 200 iterations: live handles == 0, live texts == 0!
{
  const sess = inst.createSession({ label: "arena:scalar" });
  // Warm up one call so one-time export-wrapper display token setup is excluded.
  sess.withSession(() => sess.exports.run_scalar_loop(1n));
  const hBefore = sess.handles.mark();
  const tBefore = sess.texts.mark();
  const sum = sess.withSession(() => sess.exports.run_scalar_loop(200n));
  const hAfter = sess.handles.mark();
  const tAfter = sess.texts.mark();
  const report = sess.report("arena:scalar");
  let expected = 0n;
  for (let i = 0; i < 200; i += 1) {
    expected += BigInt(i + i + (i + 19) + i);
  }
  assert.equal(sum, expected, "scalar_scratch sum mismatch");
  assert.equal(hAfter, hBefore, `scalar arena leaked handles: before=${hBefore} after=${hAfter}`);
  assert.equal(tAfter, tBefore, `scalar arena leaked texts: before=${tBefore} after=${tAfter}`);
  assert.ok(report.handles.retained < 10, `scalar arena high-water handles too large: ${report.handles.retained}`);
  assert.ok(report.texts.retained < 80, `scalar arena high-water texts too large: ${report.texts.retained}`);
  console.log(`[PASS] scalar arena (200 iters): leakedHandles=0 leakedTexts=0 peakHandles=${report.handles.retained} peakTexts=${report.texts.retained}`);
}

// 2. String return (brand-new + parent string): only returned string survives!
{
  const sess = inst.createSession({ label: "arena:string" });
  // Warm up export-wrapper display tokens.
  sess.withSession(() => sess.exports.run_scalar_loop(1n));
  const t0 = sess.texts.mark();
  const h0 = sess.handles.mark();
  const hOut = sess.withSession(() => sess.exports.build_string_arena(7n));
  assert.equal(sess.texts.read(hOut), "ok:7:260");
  assert.equal(sess.handles.mark(), h0, "build_string_arena leaked handles");
  assert.equal(sess.texts.mark(), t0 + 1, `expected exactly 1 promoted string, got ${sess.texts.mark() - t0}`);

  const parentH = sess.texts.intern("already_in_parent");
  const t1 = sess.texts.mark();
  const hSame = sess.withSession(() => sess.exports.return_parent_string_arena(parentH, 9n));
  assert.equal(hSame, parentH, "parent-owned string should pass through with same handle ID");
  assert.equal(sess.texts.mark(), t1, "return_parent_string_arena leaked texts");
  console.log(`[PASS] string arena: new string promoted (+1 text), parent string passthrough (+0 text)`);
}

// 3. Complex nested struct with bool/string/list/map/set/option/nested-struct/parent-list:
{
  const sess = inst.createSession({ label: "arena:complex" });
  const res1 = sess.withSession(() => sess.exports.verify_complex_summary(1n));
  assert.equal(res1, 51n);
  const hAfter1 = sess.handles.mark();
  const tAfter1 = sess.texts.mark();
  // Verify compact promoted graph size (far smaller than 25 junk ScratchItems + 25 junk strings + junk_map).
  assert.ok(hAfter1 < 18, `expected compact promoted handles (<18), got ${hAfter1}`);
  assert.ok(tAfter1 < 35, `expected compact promoted texts (<35), got ${tAfter1}`);
  const res2 = sess.withSession(() => sess.exports.verify_complex_summary(42n));
  assert.equal(res2, 92n);
  console.log(`[PASS] complex struct arena (bool/string/list/map/set/option/parent): handles=${hAfter1 - 1} texts=${tAfter1 - 1}`);
}

// 4. Void arena (fallthrough + early return):
{
  const sess = inst.createSession({ label: "arena:void" });
  sess.withSession(() => sess.exports.run_scalar_loop(1n));
  const h0 = sess.handles.mark();
  const t0 = sess.texts.mark();
  const n = sess.withSession(() => sess.exports.run_void_arenas(50n));
  assert.equal(n, 50n);
  assert.equal(sess.handles.mark(), h0, "void arenas leaked handles");
  assert.equal(sess.texts.mark(), t0, "void arenas leaked texts");
  console.log(`[PASS] void arena (50x fallthrough + early return): leakedHandles=0 leakedTexts=0`);
}

// 5. Method `readonly arena`:
{
  const sess = inst.createSession({ label: "arena:method" });
  const acc = sess.withSession(() => sess.exports.run_method_arena(40n));
  assert.ok(acc > 0n);
  // Only the Scorer struct + 40 returned strings + caller assertion strings (~167) survive;
  // zero of the 40 * 24 = 960 scratch strings inside format_score survive.
  assert.ok(sess.handles.mark() < 5, `method arena leaked handles: ${sess.handles.mark()}`);
  assert.ok(sess.texts.mark() < 200, `method arena leaked scratch texts: ${sess.texts.mark()}`);
  console.log(`[PASS] readonly arena method (40 iters): liveHandles=${sess.handles.mark() - 1} liveTexts=${sess.texts.mark() - 1}`);
}

// 6. Nested arena (outer arena calling inner arena 15x per round, 30 rounds):
{
  const sess = inst.createSession({ label: "arena:nested" });
  const total = sess.withSession(() => sess.exports.run_nested_arena(30n));
  assert.ok(total > 0n);
  assert.equal(sess.handles.mark(), 1, `nested arena leaked handles: ${sess.handles.mark() - 1}`);
  // 30 rounds * 15 inner * 10 scratch = 4500 scratch strings; only ~60 outer returned/expected strings survive.
  assert.ok(sess.texts.mark() < 80, `nested arena leaked scratch texts: ${sess.texts.mark()}`);
  console.log(`[PASS] nested arena (30x15=450 inner calls): liveHandles=0 liveTexts=${sess.texts.mark() - 1}`);
}

// 7. Error propagation (dynamic string throw + FaultDetail struct throw + internal catch):
{
  const sess = inst.createSession({ label: "arena:errors" });
  const count = sess.withSession(() => sess.exports.test_arena_errors(25n));
  assert.equal(count, 75n);
  // 25 rounds * 3 arena calls * 20 scratch strings = 1500 scratch strings, plus 25 FaultDetail structs.
  // Only the 25 caught FaultDetail handles (re-allocated in caller) survive, NOT the 75 scratch lists!
  assert.equal(sess.handles.mark() - 1, 25, `expected exactly 25 promoted FaultDetail structs, got ${sess.handles.mark() - 1}`);
  assert.ok(sess.texts.mark() < 120, `error arena leaked scratch texts: ${sess.texts.mark()}`);
  console.log(`[PASS] failable arena errors (string + struct + inner catch, 25 rounds): liveHandles=${sess.handles.mark() - 1} liveTexts=${sess.texts.mark() - 1}`);
}

// 8. `inf` return from arena:
{
  const sess = inst.createSession({ label: "arena:inf" });
  sess.withSession(() => sess.exports.run_scalar_loop(1n));
  const t0 = sess.texts.mark();
  const ok = sess.withSession(() => sess.exports.verify_inf_arena(30n));
  assert.equal(ok, 30n);
  // 30 rounds * 15 scratch strings = 450 scratch strings; only the caller's inf literal (+1) survives!
  assert.equal(sess.texts.mark(), t0 + 1, `inf arena leaked scratch texts: ${sess.texts.mark() - t0 - 1}`);
  console.log(`[PASS] inf arena (30 rounds): leakedTexts=0 liveHandles=${sess.handles.mark() - 1}`);
}

// 9. Redact-like quadratic string workload inside arena (40 rounds x 60 concat steps):
{
  const sess = inst.createSession({ label: "arena:redact" });
  sess.withSession(() => sess.exports.run_scalar_loop(1n));
  const t0 = sess.texts.mark();
  const acc = sess.withSession(() => sess.exports.run_redact_workload(40n));
  assert.ok(acc > 0n);
  assert.equal(sess.handles.mark(), 1, "redact workload leaked handles");
  // Without arena: 40 * 60 * 3 = 7200+ quadratic strings pinned! With arena: only 40 returned strings!
  assert.equal(sess.texts.mark() - t0, 40, `expected exactly 40 returned strings, got ${sess.texts.mark() - t0}`);
  console.log(`[PASS] redact-like quadratic workload (40x60 steps): liveHandles=0 newTexts=${sess.texts.mark() - t0} (reclaimed 7000+ intermediate strings)`);
}

// 10. Uncaught trap unwinds arena stack cleanly in withSession:
{
  const sess = inst.createSession({ label: "arena:trap" });
  sess.withSession(() => sess.exports.run_scalar_loop(1n));
  const h0 = sess.handles.mark();
  const t0 = sess.texts.mark();
  assert.throws(() => {
    sess.withSession(() => sess.exports.trap_inside_arena(1n));
  });
  assert.equal(sess.handles.mark(), h0, "uncaught trap leaked handles");
  assert.equal(sess.texts.mark(), t0, "uncaught trap leaked texts");
  console.log(`[PASS] uncaught trap unwound arena cleanly: leakedHandles=0 leakedTexts=0`);
}

console.log("[PASS] all Wasm arena memory-reclamation & promotion tests passed!");
