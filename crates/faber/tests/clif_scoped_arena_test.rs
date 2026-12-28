//! End-to-end allocation-plateau proofs, promotion tests, and regressions for
//! Phase 1 scoped `arena` functions and methods (issue #521, Epic #505).
//!
//! Run with exact arena counters:
//!   cargo test --locked -p faber --features clif-test-counters --test integration clif_scoped_arena -- --nocapture --test-threads=1
//!
//! Run semantic correctness only (zero runtime counter instrumentation):
//!   cargo test --locked -p faber --test integration clif_scoped_arena

#![cfg(feature = "mir-clif")]

#[cfg(all(feature = "run", feature = "prebuilt-clif-runtime"))]
use std::process::Command;

use radix::module::codegen::Target;
use radix::module::driver::Config;

struct JitProbeResult {
    value: i64,
    #[cfg(feature = "clif-test-counters")]
    stats: faber_rt_clif::ArenaAllocStats,
}

fn run_jit_probe(label: &str, source: &str) -> JitProbeResult {
    let dir = tempfile::tempdir().expect("tempdir");
    let entry_path = dir.path().join("main.fab");
    std::fs::write(&entry_path, source).expect("write probe source");
    let config = Config::default()
        .with_dev_locale_root()
        .with_target(Target::MirClif);

    let mut value = 0_i64;
    #[cfg(feature = "clif-test-counters")]
    let mut stats = faber_rt_clif::ArenaAllocStats::default();

    faber_cli::package::with_interpreted_lowered_package_mir(&config, &entry_path, |lowered| {
        let program = lowered.validated.program();
        let names = radix_mir::MirNames::new(
            program,
            lowered.validated.validation().types.as_table(),
            &lowered.interner,
        );
        let function = program
            .functions
            .iter()
            .find(|f| names.function(f) == "probe")
            .expect("probe function");
        let image = radix_mir_clif::emit_jit_value(
            &lowered.validated,
            &lowered.interner,
            &faber_rt_clif::runtime_symbols(),
            function.id,
        )
        .expect("CLIF JIT emit");
        let entry = image.value_entry();
        // SAFETY: `image` remains live for the duration of the arena callback.
        unsafe {
            faber_rt_clif::with_run_arena(Vec::new(), |arena| {
                let mut cell = [0_i64; 2];
                #[cfg(feature = "clif-test-counters")]
                let before = (*arena.cast::<faber_rt_clif::Arena>()).alloc_stats();
                let status = entry(arena, cell.as_mut_ptr());
                #[cfg(feature = "clif-test-counters")]
                {
                    let after = (*arena.cast::<faber_rt_clif::Arena>()).alloc_stats();
                    stats = after.delta_since(before);
                }
                assert_eq!(status, 0, "{label}: JIT exited {status}");
                assert_eq!(
                    cell[0],
                    radix_mir_clif::abi::TAG_INT,
                    "{label}: expected TAG_INT"
                );
                value = cell[1];
            });
        }
    })
    .unwrap_or_else(|errors| panic!("{label}: failed MIR validation: {errors:?}"));

    JitProbeResult {
        value,
        #[cfg(feature = "clif-test-counters")]
        stats,
    }
}

#[cfg(all(feature = "run", feature = "prebuilt-clif-runtime"))]
fn run_cli_jit(label: &str, source: &str) -> std::process::Output {
    let dir = tempfile::tempdir().expect("tempdir");
    let entry_path = dir.path().join("main.fab");
    std::fs::write(&entry_path, source).expect("write jit source");
    Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .args(["run", "--target", "clif-jit"])
        .arg(&entry_path)
        .output()
        .unwrap_or_else(|err| panic!("{label}: spawn faber run failed: {err}"))
}

#[cfg(all(feature = "run", feature = "prebuilt-clif-runtime"))]
fn build_and_run_aot(label: &str, locale: &str, source: &str) -> std::process::Output {
    let dir = tempfile::tempdir().expect("tempdir");
    let pkg = dir.path().join(label);
    std::fs::create_dir_all(pkg.join("src")).expect("create package dir");
    std::fs::write(
        pkg.join("faber.toml"),
        format!(
            "[package]\nname = \"{label}\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[locale]\nlocale = \"{locale}\"\n"
        ),
    )
    .expect("write faber.toml");
    std::fs::write(pkg.join("src/main.fab"), source).expect("write src/main.fab");
    let build = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .current_dir(&pkg)
        .args(["build", "-o", "dist"])
        .output()
        .unwrap_or_else(|err| panic!("{label}: spawn faber build failed: {err}"));
    assert!(
        build.status.success(),
        "{label}: faber build failed: stdout={} stderr={}",
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr)
    );
    Command::new(pkg.join("dist").join(label))
        .current_dir(&pkg)
        .output()
        .unwrap_or_else(|err| panic!("{label}: spawn AOT binary failed: {err}"))
}

#[cfg(all(feature = "run", feature = "prebuilt-clif-runtime"))]
fn assert_jit_and_aot_stdout(label: &str, locale: &str, source_body: &str, expected: &str) {
    let jit_source = format!("+++ toml\nlocale = \"{locale}\"\n\n+++ faber\n{source_body}");
    let jit = run_cli_jit(label, &jit_source);
    assert!(
        jit.status.success(),
        "{label} (clif-jit) failed ({:?}): stderr={}",
        jit.status.code(),
        String::from_utf8_lossy(&jit.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&jit.stdout),
        expected,
        "{label} (clif-jit) stdout mismatch"
    );

    let aot = build_and_run_aot(label, locale, source_body);
    assert!(
        aot.status.success(),
        "{label} (aot) failed ({:?}): stderr={}",
        aot.status.code(),
        String::from_utf8_lossy(&aot.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&aot.stdout),
        expected,
        "{label} (aot) stdout mismatch"
    );
}

#[cfg(feature = "clif-test-counters")]
fn print_stats(label: &str, iters: i64, s: faber_rt_clif::ArenaAllocStats) {
    println!(
        "{:<24} {:>5} {:>8} {:>9} {:>7} {:>8} {:>9} {:>8} {:>10} {:>10} {:>10}",
        label,
        iters,
        s.allocations,
        s.committed_bytes,
        s.chunk_count,
        s.child_arena_enters,
        s.child_arena_pool_hits,
        s.child_overflow_chunks_freed,
        s.child_allocations,
        s.child_requested_bytes,
        s.child_peak_committed_bytes,
    );
}

fn scalar_scratch_source(iters: i64) -> String {
    format!(
        r#"class Scratch {{
    let signed id
    let string label
    let list<signed> nums
    let map<string, int> counts
}}

fn work_scalar(signed seed) arena → signed {{
    mut list<signed> nums ← []
    mut list<string> tags ← []
    for exclusive 8 let j {{
        nums.append(seed + j)
        tags.append("item-§"(100 + ((seed + j) % 900)))
    }}
    mut map<string, int> counts ← empty
    counts["first"] ← nums[0]
    counts["last"] ← nums[7]
    let regex pat ← regex /item-[0-9]+/
    let string joined ← tags.join(",")
    let bool matched ← pat.find(joined) ⊭ none
    let inf big ← (seed ↦ inf) + (1000000000000000000 ↦ inf)
    let signed bonus ← when matched then 1 else 0
    let Scratch rec ← Scratch {{
        id ← seed,
        label ← joined,
        nums ← nums,
        counts ← counts
    }}
    let signed big_mod ← (big % (97 ↦ inf)) ↦ signed ⊥ 0
    return rec.nums[0] + rec.counts["last"] + bonus + big_mod
}}

fn probe() → signed {{
    mut signed total ← 0
    for exclusive {iters} let i {{
        total ← total + work_scalar(i)
    }}
    return total
}}"#
    )
}

fn promotable_scratch_source(iters: i64) -> String {
    format!(
        r#"class Summary {{
    let signed id
    let string tag
    let signed score
}}

fn work_promote(signed seed) arena → Summary {{
    mut list<signed> scratch_nums ← []
    mut list<string> scratch_tags ← []
    for exclusive 16 let j {{
        scratch_nums.append(seed + j)
        scratch_tags.append("k§"(100 + ((seed + j) % 900)))
    }}
    mut map<string, int> scratch_map ← empty
    scratch_map["a"] ← scratch_nums[0]
    scratch_map["b"] ← scratch_nums[15]
    let regex pat ← regex /k[0-9]+/
    let string joined ← scratch_tags.join(":")
    let bool hit ← pat.find(joined) ⊭ none
    let inf big ← (seed ↦ inf) * (3 ↦ inf)
    let signed rem ← (big % (11 ↦ inf)) ↦ signed ⊥ 0
    let signed bonus ← when hit then 1 else 0
    return Summary {{
        id ← seed,
        tag ← "s§"(100 + (seed % 900)),
        score ← scratch_map["a"] + scratch_map["b"] + rem + bonus
    }}
}}

fn probe() → signed {{
    mut signed total ← 0
    mut Summary last ← Summary {{ id ← -1, tag ← "", score ← 0 }}
    for exclusive {iters} let i {{
        let Summary s ← work_promote(i)
        total ← total + s.score
        last ← s
    }}
    if last.id ≢ {iters} - 1 {{
        return -1
    }}
    if last.tag ≢ "s§"(100 + (({iters} - 1) % 900)) {{
        return -2
    }}
    return total
}}"#
    )
}

fn rodata_passthrough_source(iters: i64) -> String {
    format!(
        r#"fn pick_rodata(signed flag) arena → string {{
    mut list<signed> scratch ← []
    for exclusive 8 let j {{
        scratch.append(flag + j)
    }}
    if scratch[0] % 2 ≡ 0 {{
        return "even"
    }}
    return "odd"
}}

fn probe() → signed {{
    mut signed total ← 0
    for exclusive {iters} let i {{
        let string s ← pick_rodata(i)
        total ← total + s.length()
    }}
    return total
}}"#
    )
}

fn parent_owned_passthrough_source(iters: i64) -> String {
    format!(
        r#"class Boxed {{
    let signed id
    let string text
}}

fn bounce_parent(Boxed existing, signed round) arena → Boxed {{
    mut list<signed> scratch ← []
    for exclusive 8 let j {{
        scratch.append(round + j)
    }}
    if scratch[0] ≺ 0 {{
        return Boxed {{ id ← -1, text ← "never" }}
    }}
    return existing
}}

fn probe() → signed {{
    let Boxed seed ← Boxed {{ id ← 42, text ← "parent-owned-value-longer-than-short" }}
    mut signed total ← 0
    for exclusive {iters} let i {{
        let Boxed out ← bounce_parent(seed, i)
        total ← total + out.id
    }}
    return total
}}"#
    )
}

#[test]
fn clif_scoped_arena_allocation_plateau_jit_and_aot() {
    #[cfg(feature = "clif-test-counters")]
    {
        println!("\n=== CLIF Scoped Arena Allocation Plateau ===");
        println!(
            "{:<24} {:>5} {:>8} {:>9} {:>7} {:>8} {:>9} {:>8} {:>10} {:>10} {:>10}",
            "case",
            "iters",
            "root_al",
            "root_comm",
            "root_ch",
            "enters",
            "pool_hits",
            "ovf_free",
            "child_al",
            "child_req",
            "child_peak"
        );
    }

    let scalar_50_src = format!(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n{}",
        scalar_scratch_source(50)
    );
    let scalar_500_src = format!(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n{}",
        scalar_scratch_source(500)
    );
    let s50 = run_jit_probe("scalar_50", &scalar_50_src);
    let s500 = run_jit_probe("scalar_500", &scalar_500_src);
    assert!(s50.value > 0 && s500.value > s50.value);

    let promo_50_src = format!(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n{}",
        promotable_scratch_source(50)
    );
    let promo_500_src = format!(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n{}",
        promotable_scratch_source(500)
    );
    let p50 = run_jit_probe("promo_50", &promo_50_src);
    let p500 = run_jit_probe("promo_500", &promo_500_src);
    assert!(p50.value > 0 && p500.value > p50.value);

    let rodata_50_src = format!(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n{}",
        rodata_passthrough_source(50)
    );
    let rodata_500_src = format!(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n{}",
        rodata_passthrough_source(500)
    );
    let r50 = run_jit_probe("rodata_50", &rodata_50_src);
    let r500 = run_jit_probe("rodata_500", &rodata_500_src);
    assert_eq!(r50.value, 25 * 4 + 25 * 3);
    assert_eq!(r500.value, 250 * 4 + 250 * 3);

    let parent_50_src = format!(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n{}",
        parent_owned_passthrough_source(50)
    );
    let parent_500_src = format!(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n{}",
        parent_owned_passthrough_source(500)
    );
    let b50 = run_jit_probe("parent_50", &parent_50_src);
    let b500 = run_jit_probe("parent_500", &parent_500_src);
    assert_eq!(b50.value, 50 * 42);
    assert_eq!(b500.value, 500 * 42);

    #[cfg(feature = "clif-test-counters")]
    {
        print_stats("scalar_scratch", 50, s50.stats);
        print_stats("scalar_scratch", 500, s500.stats);
        print_stats("promotable_scratch", 50, p50.stats);
        print_stats("promotable_scratch", 500, p500.stats);
        print_stats("rodata_passthrough", 50, r50.stats);
        print_stats("rodata_passthrough", 500, r500.stats);
        print_stats("parent_passthrough", 50, b50.stats);
        print_stats("parent_passthrough", 500, b500.stats);

        // Scalar-returning arena loop: zero root retention growth across 10x iterations.
        assert_eq!(s50.stats.committed_bytes, s500.stats.committed_bytes);
        assert_eq!(s50.stats.chunk_count, s500.stats.chunk_count);
        assert_eq!(s50.stats.child_arena_enters, 50);
        assert_eq!(s50.stats.child_arena_pool_hits, 49);
        assert_eq!(s500.stats.child_arena_enters, 500);
        assert_eq!(s500.stats.child_arena_pool_hits, 499);
        assert_eq!(s50.stats.child_overflow_chunks_freed, 0);
        assert_eq!(s500.stats.child_overflow_chunks_freed, 0);
        assert_eq!(
            s50.stats.child_peak_committed_bytes,
            s500.stats.child_peak_committed_bytes
        );
        assert!(s500.stats.child_allocations > s50.stats.child_allocations * 5);

        // Promotable-returning arena loop: warm child pool plateaus with zero OS churn,
        // and only small promoted results enter the root arena.
        assert_eq!(p50.stats.child_arena_enters, 50);
        assert_eq!(p50.stats.child_arena_pool_hits, 49);
        assert_eq!(p500.stats.child_arena_enters, 500);
        assert_eq!(p500.stats.child_arena_pool_hits, 499);
        assert_eq!(p50.stats.child_overflow_chunks_freed, 0);
        assert_eq!(p500.stats.child_overflow_chunks_freed, 0);
        assert_eq!(
            p50.stats.child_peak_committed_bytes,
            p500.stats.child_peak_committed_bytes
        );
        assert!(
            p500.stats.committed_bytes < p500.stats.child_requested_bytes,
            "promoted root committed ({}) should stay well below child scratch requested ({})",
            p500.stats.committed_bytes,
            p500.stats.child_requested_bytes
        );

        // Rodata & parent-owned passthroughs trigger owns_ptr fast path: flat root bytes!
        assert_eq!(r50.stats.allocations, 0);
        assert_eq!(r500.stats.allocations, 0);
        assert_eq!(r50.stats.committed_bytes, 0);
        assert_eq!(r500.stats.committed_bytes, 0);
        assert_eq!(r500.stats.child_arena_pool_hits, 499);
        assert_eq!(r500.stats.child_overflow_chunks_freed, 0);

        assert_eq!(b50.stats.allocations, b500.stats.allocations);
        assert_eq!(b50.stats.committed_bytes, b500.stats.committed_bytes);
        assert_eq!(b50.stats.chunk_count, b500.stats.chunk_count);
        assert_eq!(b500.stats.child_arena_pool_hits, 499);
        assert_eq!(b500.stats.child_overflow_chunks_freed, 0);
    }

    #[cfg(all(feature = "run", feature = "prebuilt-clif-runtime"))]
    {
        let aot_body = format!(
            "import from \"norma:console\" let console\n\n{}\n\nmain {{\n    console.out ⇇ \"§\\n\"(probe())\n}}\n",
            scalar_scratch_source(500)
        );
        assert_jit_and_aot_stdout(
            "arena_plateau_scalar",
            "en",
            &aot_body,
            &format!("{}\n", s500.value),
        );

        let promo_body = format!(
            "import from \"norma:console\" let console\n\n{}\n\nmain {{\n    console.out ⇇ \"§\\n\"(probe())\n}}\n",
            promotable_scratch_source(500)
        );
        assert_jit_and_aot_stdout(
            "arena_plateau_promo",
            "en",
            &promo_body,
            &format!("{}\n", p500.value),
        );
    }
}

#[test]
fn clif_scoped_arena_promoted_returns_and_errors_jit_and_aot() {
    #[cfg(all(feature = "run", feature = "prebuilt-clif-runtime"))]
    {
        let body = r#"import from "norma:console" let console

class Pair {
    let signed a
    let string label
}

union ResultShape {
    Ok {
        signed value
        string note
    },
    Empty
}

class AppError {
    let signed code
    let string detail
}

fn make_pair(signed x) arena → Pair {
    mut list<signed> tmp ← []
    for exclusive 8 let j {
        tmp.append(x + j)
    }
    return Pair { a ← tmp[0] + tmp[7], label ← "p§"(x) }
}

fn make_union(bool present, signed x) arena → ResultShape {
    if present {
        return variant Ok { value ← x * 2, note ← "ok-§"(x) }
    }
    return variant Empty
}

fn make_map(signed x) arena → map<string, int> {
    mut map<string, int> out ← empty
    out["k1"] ← x
    out["k2"] ← x + 10
    return out
}

fn make_pages() arena → pages[1] ⇥ string {
    mut list<words[32]> blocks ← []
    for exclusive 32 {
        blocks.append(0x0F)
    }
    let pages[1] page ↤ blocks
    return page
}

fn make_opt(bool some, signed x) arena → Pair ∪ none {
    if some {
        return Pair { a ← x, label ← "opt-§"(x) }
    }
    return null
}

fn fail_scalar(bool bad) arena → signed ⇥ int {
    if bad {
        throw 404
    }
    return 7
}

fn fail_promo(bool bad) arena → string ⇥ AppError {
    if bad {
        throw AppError { code ← 503, detail ← "busy-detail-string" }
    }
    return "ready"
}

main {
    let Pair p ← make_pair(10)
    let ResultShape u1 ← make_union(true, 6)
    let ResultShape u2 ← make_union(false, 6)
    let map<string, int> m ← make_map(5)
    let pages[1] pg ← make_pages()
    let Pair ∪ none o1 ← make_opt(true, 9)
    let Pair ∪ none o2 ← make_opt(false, 9)

    mut signed u1_val ← 0
    match u1 {
        case Ok let value, ? {
            u1_val ← value
        }
        case Empty {
            u1_val ← -1
        }
    }
    mut signed u2_val ← 0
    match u2 {
        case Ok let value, ? {
            u2_val ← value
        }
        case Empty {
            u2_val ← -1
        }
    }

    mut signed scalar_err ← 0
    do {
        let signed ? ← fail_scalar(true)
    } catch e {
        scalar_err ← e
    }

    mut string promo_err ← ""
    do {
        let string ? ← fail_promo(true)
    } catch e {
        promo_err ← "§:§"(e.code, e.detail)
    }

    let signed ok_scalar ← fail_scalar(false) ⊥ -1
    let string ok_promo ← fail_promo(false) ⊥ "err"
    let b32 pg_word ← pg[0][0]
    let signed o1_a ← o1?a ⁇ -1
    let bool o2_none ← o2 ⊨ none

    console.out ⇇ "§ §\n"(p.a, p.label)
    console.out ⇇ "§ §\n"(u1_val, u2_val)
    console.out ⇇ "§ §\n"(m["k1"], m["k2"])
    console.out ⇇ "§\n"(pg_word ≡ 0x0000000F)
    console.out ⇇ "§ §\n"(o1_a, o2_none)
    console.out ⇇ "§ §\n"(ok_scalar, scalar_err)
    console.out ⇇ "§ §\n"(ok_promo, promo_err)
}
"#;
        let expected = "27 p10\n12 -1\n5 15\ntrue\n9 true\n7 404\nready 503:busy-detail-string\n";
        assert_jit_and_aot_stdout("arena_promoted_returns", "en", body, expected);
    }
}

#[test]
fn clif_scoped_arena_regressions_jit_and_aot() {
    #[cfg(all(feature = "run", feature = "prebuilt-clif-runtime"))]
    {
        // 1. Nested arena + plain callee + Norma console I/O + parent-owned long non-ASCII TextView + tensor.
        let regressions_body = r#"import from "norma:console" let console

class BoxText {
    let string value
}

fn plain_add(signed a, signed b) → signed {
    return a + b
}

fn inner_arena(signed x) arena → BoxText {
    mut list<signed> tmp ← []
    for exclusive 8 let j {
        tmp.append(x + j)
    }
    return BoxText { value ← "in-§"(plain_add(tmp[0], tmp[7])) }
}

fn outer_arena(signed x) arena → string {
    let BoxText inner ← inner_arena(x)
    console.out ⇇ "io:§\n"(inner.value)
    return "out:§"(inner.value)
}

fn slice_parent_text(string s) arena → string {
    mut list<string> churn ← []
    for exclusive 16 let j {
        churn.append("churn-§"(j))
    }
    let string piece ← s.slice(10, 14) ⊥ ""
    return piece
}

fn make_tensor_in_arena(f32 v) arena → tensor<f32, [4]> {
    mut list<signed> scratch ← []
    for exclusive 16 let j {
        scratch.append(j)
    }
    return [v, v + 1.0, v + 2.0, v + 3.0] ↦ tensor<f32, [4]>
}

fn overwrite_child(signed seed) arena → signed {
    mut list<string> garbage ← []
    for exclusive 32 let j {
        garbage.append("overwrite-payload-§"(seed + j))
    }
    return garbage.length()
}

main {
    let string nested1 ← outer_arena(10)
    let string nested2 ← outer_arena(20)

    mut list<string> parts ← []
    for exclusive 1200 {
        parts.append("é")
    }
    let string long_text ← parts.join("")
    let string sliced ← slice_parent_text(long_text)
    let signed ? ← overwrite_child(1)
    let signed ? ← overwrite_child(2)
    let string after_slice ← long_text.slice(10, 14) ⊥ ""

    let tensor<f32, [4]> t ← make_tensor_in_arena(2.0)
    let signed ? ← overwrite_child(3)
    let f32 tsum ← t.sum()

    console.out ⇇ "§ | §\n"(nested1, nested2)
    console.out ⇇ "§ | § | §\n"(sliced, after_slice, long_text.length())
    console.out ⇇ "§\n"(tsum)
}
"#;
        let expected_reg = "io:in-27\nio:in-47\nout:in-27 | out:in-47\néééé | éééé | 1200\n14.0\n";
        assert_jit_and_aot_stdout("arena_regressions_en", "en", regressions_body, expected_reg);

        // 2. Latin locale DisplayTokens inside an arena function.
        let latin_body = r#"importa ex "norma:console"

genus Nota {
    sit bivalens ok
    sit textus nomen
}

functio proba(bivalens flag) arena → Nota {
    varia lista<signatus> scratch ← []
    itera ante 4 sit i {
        scratch.appende(i)
    }
    redde Nota { ok ← flag, nomen ← "§"(flag) }
}

incipit {
    sit Nota n ← proba(verum)
    console.out ⇇ "§ §\n"(n.ok, n.nomen)
}
"#;
        assert_jit_and_aot_stdout("arena_regressions_la", "la", latin_body, "verum verum\n");

        // 3. Recursive arena function hitting CALL_DEPTH_LIMIT traps cleanly (exit 70).
        let recurse_body = r#"import from "norma:console" let console

fn deep(signed n) arena → signed {
    return deep(n + 1) + 1
}

main {
    console.out ⇇ "§\n"(deep(0))
}
"#;
        let jit_src = format!("+++ toml\nlocale = \"en\"\n\n+++ faber\n{recurse_body}");
        let jit_trap = run_cli_jit("arena_recurse_trap", &jit_src);
        assert_eq!(
            jit_trap.status.code(),
            Some(70),
            "expected JIT call-depth trap exit 70, got {:?} stderr={}",
            jit_trap.status.code(),
            String::from_utf8_lossy(&jit_trap.stderr)
        );
        let aot_trap = build_and_run_aot("arena_recurse_trap", "en", recurse_body);
        assert_eq!(
            aot_trap.status.code(),
            Some(70),
            "expected AOT call-depth trap exit 70, got {:?} stderr={}",
            aot_trap.status.code(),
            String::from_utf8_lossy(&aot_trap.stderr)
        );
    }
}
