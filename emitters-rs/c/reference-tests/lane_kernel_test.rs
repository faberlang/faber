#![cfg(feature = "private-tests")]
//! C emission and execution proofs for lane kernels on the pthread chunk pool.
//!
//! The bracket-range regression compiles its source and stdout oracle directly from the
//! kernel-launch corpus, and the ignored thread-host-map comparison does the same for a
//! bench corpus case; other focused programs remain inline. The exact output is asserted at
//! fixed worker counts. Refusal tests pin the named not-yet reasons by diagnostic identity.

use crate::lane_kernel::{
    LANE_BODY_REFUSAL, LANE_NESTED_LOOP_REFUSAL, LANE_STATEMENTS_REFUSAL, LANE_STORE_REFUSAL,
    LANE_WINDOW_REFUSAL,
};
use crate::test_support::{
    emitted, inline, program, rejected, rejected_construct, run_c_with_exact_host_chunks,
    run_c_with_worker_count,
};
use radix_codegen_shared::HostWorkerCount;
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static NEXT_STRICT_COMPILE: AtomicUsize = AtomicUsize::new(0);
static NEXT_SANITIZED_RUN: AtomicUsize = AtomicUsize::new(0);

/// Compile generated C under the strict warning set of the repo's C build recipe
/// (`-Wall -Wextra -Werror -Wno-unused-variable`), asserting it builds.
///
/// The shared unit harness compiles with plain `-std=gnu11`, which leaves an
/// unused parameter a non-fatal warning, so only this mirror of the corpus
/// recipe's flags turns a dropped `(void)` mark into a failure.
fn strict_compile_succeeds(name: &str, code: &str) {
    let sequence = NEXT_STRICT_COMPILE.fetch_add(1, Ordering::Relaxed);
    let directory = std::env::temp_dir().join(format!(
        "radix-hir-c-strict-{}-{sequence}",
        std::process::id()
    ));
    std::fs::create_dir_all(&directory).expect("create strict-compile directory");
    let source = directory.join("main.c");
    let artifact = directory.join("main");
    std::fs::write(&source, code).expect("write strict-compile source");
    let runtime = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../runtime/c");
    let compiler = std::env::var_os("CC").unwrap_or_else(|| "cc".into());
    let build = Command::new(compiler)
        .args([
            "-std=c11",
            "-pedantic",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wno-unused-variable",
            "-pthread",
        ])
        .arg("-I")
        .arg(&runtime)
        .arg(&source)
        .arg("-lm")
        .arg("-o")
        .arg(&artifact)
        .output()
        .expect("run C compiler for strict compile");
    let stderr = String::from_utf8_lossy(&build.stderr).into_owned();
    let _ = std::fs::remove_dir_all(&directory);
    assert!(
        build.status.success(),
        "strict compilation of {name} failed:\n{stderr}"
    );
}

fn run_sanitized_with_worker_count(body: &str, workers: HostWorkerCount) -> String {
    let sequence = NEXT_SANITIZED_RUN.fetch_add(1, Ordering::Relaxed);
    let directory = std::env::temp_dir().join(format!(
        "radix-hir-c-sanitized-{}-{sequence}",
        std::process::id()
    ));
    std::fs::create_dir_all(&directory).expect("create sanitized-run directory");
    let source = directory.join("main.c");
    let artifact = directory.join("main");
    let code = crate::with_host_worker_count(program("lane-fault.fab", &inline(body)), workers);
    std::fs::write(&source, code).expect("write sanitized-run source");
    let runtime = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../runtime/c");
    let compiler = std::env::var_os("CC").unwrap_or_else(|| "cc".into());
    let build = Command::new(compiler)
        .args([
            "-std=c11",
            "-pedantic",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wno-unused-variable",
            "-fsanitize=undefined,address",
            "-fno-sanitize-recover=all",
            "-pthread",
        ])
        .arg("-I")
        .arg(&runtime)
        .arg(&source)
        .arg("-lm")
        .arg("-o")
        .arg(&artifact)
        .output()
        .expect("run C compiler for sanitized lane program");
    assert!(
        build.status.success(),
        "sanitized lane program compilation failed:\n{}",
        String::from_utf8_lossy(&build.stderr)
    );
    let run = Command::new(artifact)
        .env("ASAN_OPTIONS", "detect_leaks=0")
        .output()
        .expect("run sanitized lane program");
    let _ = std::fs::remove_dir_all(&directory);
    assert!(
        run.status.success(),
        "sanitized lane program failed with {}:\n{}",
        run.status,
        String::from_utf8_lossy(&run.stderr)
    );
    String::from_utf8(run.stdout).expect("sanitized lane stdout is UTF-8")
}

fn workers(count: u32) -> HostWorkerCount {
    HostWorkerCount::Fixed(NonZeroU32::new(count).expect("positive worker count"))
}

const SCATTER: &str = r#"
@ public
kernel scatter(tensor<f32, [128]> src, mut tensor<f32, [128]> out) → void {
    for from src at [i] thread lane let v {
        out[[i]] ← v * v - 0.5
    }
}

main {
    mut tensor<f32, [128]> src ← tf32[128] {}
    mut tensor<f32, [128]> out ← tf32[128] {}

    for range 0 ‥ 128 let i {
        src[[i]] ← (i - 64) ↦ f32
    }

    scatter(src, mut out)

    for range 0 ‥ 128 let i {
        print out[[i]]
    }
}
"#;

const SCATTER_STDOUT: &str = "4095.5\n3968.5\n3843.5\n3720.5\n3599.5\n3480.5\n3363.5\n3248.5\n3135.5\n3024.5\n2915.5\n2808.5\n2703.5\n2600.5\n2499.5\n2400.5\n2303.5\n2208.5\n2115.5\n2024.5\n1935.5\n1848.5\n1763.5\n1680.5\n1599.5\n1520.5\n1443.5\n1368.5\n1295.5\n1224.5\n1155.5\n1088.5\n1023.5\n960.5\n899.5\n840.5\n783.5\n728.5\n675.5\n624.5\n575.5\n528.5\n483.5\n440.5\n399.5\n360.5\n323.5\n288.5\n255.5\n224.5\n195.5\n168.5\n143.5\n120.5\n99.5\n80.5\n63.5\n48.5\n35.5\n24.5\n15.5\n8.5\n3.5\n0.5\n-0.5\n0.5\n3.5\n8.5\n15.5\n24.5\n35.5\n48.5\n63.5\n80.5\n99.5\n120.5\n143.5\n168.5\n195.5\n224.5\n255.5\n288.5\n323.5\n360.5\n399.5\n440.5\n483.5\n528.5\n575.5\n624.5\n675.5\n728.5\n783.5\n840.5\n899.5\n960.5\n1023.5\n1088.5\n1155.5\n1224.5\n1295.5\n1368.5\n1443.5\n1520.5\n1599.5\n1680.5\n1763.5\n1848.5\n1935.5\n2024.5\n2115.5\n2208.5\n2303.5\n2400.5\n2499.5\n2600.5\n2703.5\n2808.5\n2915.5\n3024.5\n3135.5\n3248.5\n3363.5\n3480.5\n3599.5\n3720.5\n3843.5\n3968.5\n";

const SPLIT: &str = r#"
@ public
kernel split(tensor<f32, [64]> src, mut tensor<f32, [64]> doubled, mut tensor<f32, [64]> tripled) → void {
    for from src at [i] thread lane let v {
        doubled[[i]] ← v * 2.0
        tripled[[i]] ← v * 3.0 + 1.0
    }
}

main {
    mut tensor<f32, [64]> src ← tf32[64] {}
    mut tensor<f32, [64]> doubled ← tf32[64] {}
    mut tensor<f32, [64]> tripled ← tf32[64] {}

    for range 0 ‥ 64 let i {
        src[[i]] ← (i + 1) ↦ f32
    }

    split(src, mut doubled, mut tripled)

    for range 0 ‥ 64 let i {
        print "§ § §"(i, doubled[[i]], tripled[[i]])
    }
}
"#;

const SPLIT_STDOUT: &str = "0 2.0 4.0\n1 4.0 7.0\n2 6.0 10.0\n3 8.0 13.0\n4 10.0 16.0\n5 12.0 19.0\n6 14.0 22.0\n7 16.0 25.0\n8 18.0 28.0\n9 20.0 31.0\n10 22.0 34.0\n11 24.0 37.0\n12 26.0 40.0\n13 28.0 43.0\n14 30.0 46.0\n15 32.0 49.0\n16 34.0 52.0\n17 36.0 55.0\n18 38.0 58.0\n19 40.0 61.0\n20 42.0 64.0\n21 44.0 67.0\n22 46.0 70.0\n23 48.0 73.0\n24 50.0 76.0\n25 52.0 79.0\n26 54.0 82.0\n27 56.0 85.0\n28 58.0 88.0\n29 60.0 91.0\n30 62.0 94.0\n31 64.0 97.0\n32 66.0 100.0\n33 68.0 103.0\n34 70.0 106.0\n35 72.0 109.0\n36 74.0 112.0\n37 76.0 115.0\n38 78.0 118.0\n39 80.0 121.0\n40 82.0 124.0\n41 84.0 127.0\n42 86.0 130.0\n43 88.0 133.0\n44 90.0 136.0\n45 92.0 139.0\n46 94.0 142.0\n47 96.0 145.0\n48 98.0 148.0\n49 100.0 151.0\n50 102.0 154.0\n51 104.0 157.0\n52 106.0 160.0\n53 108.0 163.0\n54 110.0 166.0\n55 112.0 169.0\n56 114.0 172.0\n57 116.0 175.0\n58 118.0 178.0\n59 120.0 181.0\n60 122.0 184.0\n61 124.0 187.0\n62 126.0 190.0\n63 128.0 193.0\n";

#[test]
fn disjoint_writes_stay_byte_identical_at_fixed_1_2_and_7() {
    let code = emitted(SCATTER);
    assert!(code.contains("faber_lane_chunk_"), "{code}");
    assert!(code.contains("faber_lane_launch("), "{code}");
    assert!(code.contains("faber_lane_log_write("), "{code}");
    for count in [1, 2, 7] {
        assert_eq!(
            run_c_with_worker_count(SCATTER, workers(count)),
            SCATTER_STDOUT,
            "disjoint scatter with {count} workers"
        );
    }
}

#[test]
fn two_mut_outputs_are_written_independently_at_fixed_1_2_and_7() {
    for count in [1, 2, 7] {
        assert_eq!(
            run_c_with_worker_count(SPLIT, workers(count)),
            SPLIT_STDOUT,
            "independent outputs with {count} workers"
        );
    }
}

#[test]
fn host_lane_production_checkpoint_and_dispatch() {
    assert_eq!(
        crate::test_support::run_c_code(include_str!(
            "../../../runtime/c/tests/host_lane_policy_test.c"
        )),
        ""
    );
}

#[test]
fn admitted_host_lane_loop_runs_through_exact_shared_chunks() {
    let body = r#"
main {
    mut list<int> src ← []
    for exclusive 128 let i {
        src.append(i + 1)
    }
    let int multiplier ← 7
    for from src at [i] thread lane let value {
        src[i] ← value * multiplier
    }
    mut int total ← 0
    for from src let value { total ← total + value }
    print total
}
"#;
    let code = program("host-lane.fab", &inline(body));
    assert!(code.contains("faber_host_lane_launch("), "{code}");
    assert!(code.contains("faber_host_lane_chunk_"), "{code}");
    for chunks in [1, 2, 16] {
        assert_eq!(
            run_c_with_exact_host_chunks(body, workers(chunks as u32), chunks),
            "57792\n",
            "exact host chunk count {chunks}"
        );
    }
}

/// Operator-run exact-chunk comparison for the `thread-host-map` benchmark shape.
///
/// The benchmark's host lane reads `seeds` and writes `hashes`: distinct collection roots,
/// which the alias-safety policy treats as possibly shared storage, so the emitter keeps the
/// sequential fallback. This is a fallback stdout comparison, not a launcher-dispatch proof:
/// forced exact chunk counts and fixed worker counts must leave the benchmark's stdout
/// byte-for-byte equal to the corpus oracle. Admitting the launcher would need an
/// alias-disjointness proof for the two roots; until then the exact-chunk override is inert.
#[test]
#[ignore = "executes the thread-host-map benchmark; operator-run only"]
fn host_lane_thread_host_map_exact_chunks() {
    let source = r#"main {
    mut list<int> seeds ← []
    mut list<int> hashes ← []
    mut int seed ← 1

    for exclusive 512 let i {
        seed ← seed * 48271 % 2147483647
        seeds.append(seed)
        hashes.append(0)
    }

    for from seeds at [i] thread lane let start {
        mut int h ← start

        for exclusive 27000 let step {
            h ← h * 48271 % 2147483647
        }

        hashes[i] ← h
    }

    mut int total ← 0
    mut int top ← 0

    for from hashes let h {
        total ← total + h

        if h ≻ top {
            top ← h
        }
    }

    print total
    print top
}"#;
    let oracle = "563632894576\n2139388771\n";
    let code = program("thread-host-map.fab", &inline(source));
    assert!(
        !code.contains("faber_host_lane_launch("),
        "thread-host-map must keep the sequential fallback while its read and write roots\n lack an alias-disjointness proof:\n{code}"
    );
    let mut outputs = Vec::new();
    for count in [2u32, 4] {
        for chunks in [1usize, 2, 16] {
            let stdout = run_c_with_exact_host_chunks(source, workers(count), chunks);
            assert_eq!(
                stdout, oracle,
                "fallback stdout with {count} workers and exact chunks {chunks}"
            );
            outputs.push(stdout);
        }
    }
    assert!(
        outputs.windows(2).all(|pair| pair[0] == pair[1]),
        "every forced chunk count must print the same fallback stdout"
    );
}

#[test]
fn host_lane_distinct_collection_roots_fall_back() {
    for read in ["value", "src[0]"] {
        let body = format!(
            r#"
main {{
    mut list<int> src ← [1, 2, 3, 4]
    mut list<int> dst ← [0, 0, 0, 0]
    for from src at [i] thread lane let value {{
        dst[i] ← {read}
    }}
    print dst
}}
"#
        );
        let code = program("host-lane-alias.fab", &inline(&body));
        assert!(!code.contains("faber_host_lane_launch("), "{code}");
        let expected = if read == "value" {
            "[1, 2, 3, 4]\n"
        } else {
            "[1, 1, 1, 1]\n"
        };
        assert_eq!(run_c_with_exact_host_chunks(&body, workers(2), 2), expected);
    }
}

#[test]
fn host_lane_alias_read_is_refused_by_semantics() {
    let body = r#"
main {
    mut list<int> src ← [1, 2, 3, 4]
    let list<int> alias ← src
    for from src at [i] thread lane let value {
        src[i] ← value + alias[0]
    }
    print src
}
"#;
    let result = crate::test_support::compile_c("host-lane-shared-storage.fab", &inline(body));
    assert!(result.output.is_none());
    assert!(result.diagnostics.iter().any(|diagnostic| {
        diagnostic.code == Some("SEM010")
            && diagnostic
                .args
                .iter()
                .any(|arg| arg.name == "issue" && arg.value == "filum_independence_unproven")
    }));
}

#[test]
fn host_lane_helper_keeps_module_constants() {
    let body = r#"
const int FACTOR = 7
main {
    mut list<int> src ← [1, 2, 3, 4]
    for from src at [i] thread lane let value {
        src[i] ← value * FACTOR
    }
    print src
}
"#;
    let code = program("host-lane-constant.fab", &inline(body));
    assert!(code.contains("faber_host_lane_launch("), "{code}");
    assert_eq!(
        run_c_with_exact_host_chunks(body, workers(2), 2),
        "[7, 14, 21, 28]\n"
    );
}

#[test]
fn effectful_host_lane_body_keeps_the_sequential_fallback() {
    let body = r#"
main {
    mut list<int> src ← []
    mut list<int> dst ← []
    for exclusive 4 let i {
        src.append(i + 1)
        dst.append(0)
    }
    for from src at [i] thread lane let value {
        if value ≻ 0 {
            dst[i] ← value
        } else {
            dst[i] ← 0
        }
    }
}
"#;
    let code = program("host-lane-fallback.fab", &inline(body));
    assert!(!code.contains("faber_host_lane_launch("), "{code}");
    assert!(
        code.contains("for ("),
        "sequential fallback missing:\n{code}"
    );
}

#[test]
fn non_failing_lane_kernels_compile_under_strict_warnings() {
    // A lane kernel that cannot fail never writes `fault_lane`/`fault_error`;
    // the callback must still mark those parameters used or the recipe's
    // `-Wextra -Werror` rejects the unused parameters.
    strict_compile_succeeds("scatter", &program("scatter.fab", &inline(SCATTER)));
    strict_compile_succeeds("split", &program("split.fab", &inline(SPLIT)));
    // A failable lane kernel writes the fault stores; the `(void)` marks must
    // not disturb that path either.
    let thrower = r#"
@ public
kernel thrower(tensor<i32, [8]> src, mut tensor<i32, [8]> out) → void ⇥ string {
    for from src at [i] thread lane let v {
        out[[i]] ← v
        if i ≡ 3 { throw "strict" }
    }
}
main {
    mut tensor<i32, [8]> src ← ti32[8] {}
    mut tensor<i32, [8]> out ← ti32[8] {}
    for range 0 ‥ 8 let i { src[[i]] ← i }
    do all { thrower(src, mut out) }
    catch err { print err }
}
"#;
    strict_compile_succeeds("thrower", &program("thrower.fab", &inline(thrower)));
}

#[test]
fn a_lane_writing_kernel_is_a_positive_run_at_fixed_1_2_and_7() {
    // The lane-writing kernel the grid slice refused now runs on the chunk pool.
    let source = r#"
@ public
kernel lanes(mut tensor<f32, [4]> out) → void {
    for from out at [i] thread lane let x { out[[i]] ← x + 1.0 }
}
main {
    mut tensor<f32, [4]> out ← tf32[4] {}
    for range 0 ‥ 4 let i {
        out[[i]] ← (i + 1) ↦ f32
    }
    lanes(mut out)
    for range 0 ‥ 4 let i {
        print out[[i]]
    }
}
"#;
    for count in [1, 2, 7] {
        assert_eq!(
            run_c_with_worker_count(source, workers(count)),
            "2.0\n3.0\n4.0\n5.0\n",
            "lane writes with {count} workers"
        );
    }
}

#[test]
fn lowest_lane_fault_commits_only_the_prefix_at_fixed_1_2_and_7() {
    let source = r#"
@ public
kernel thrower(tensor<i32, [64]> src, mut tensor<i32, [64]> out) → void ⇥ string {
    for from src at [i] thread lane let v {
        out[[i]] ← v
        if i ≡ 51 { throw "site at lane 51" }
        if i ≡ 37 { throw "site at lane 37" }
        if i ≡ 52 { throw "site at lane 52" }
    }
}
main {
    mut tensor<i32, [64]> src ← ti32[64] {}
    mut tensor<i32, [64]> out ← ti32[64] {}
    for range 0 ‥ 64 let i { src[[i]] ← (i + 1) * 10 }
    do all { thrower(src, mut out) }
    catch err { print err }
    print out[[0]]
    print out[[36]]
    print out[[37]]
    print out[[38]]
    print out[[63]]
}
"#;
    for count in [1, 2, 7] {
        assert_eq!(
            run_c_with_worker_count(source, workers(count)),
            "site at lane 37\n10\n370\n380\n0\n0\n",
            "lowest-lane fault with {count} workers"
        );
    }
}

#[test]
fn a_lane_fault_reaches_the_next_host_read_and_handler() {
    let source = r#"
@ public
kernel thrower(tensor<i32, [32]> src, mut tensor<i32, [32]> out) → void ⇥ string {
    for from src at [i] thread lane let v {
        out[[i]] ← v
        if i ≡ 8 { throw "fault at lane 8" }
    }
}
main {
    mut tensor<i32, [32]> src ← ti32[32] {}
    mut tensor<i32, [32]> out ← ti32[32] {}
    for range 0 ‥ 32 let i { src[[i]] ← i + 1 }
    do all {
        thrower(src, mut out)
        print out[[0]]
        print "read returned"
    }
    catch err { print err }
    print out[[0]]
}
"#;
    for count in [1, 2, 7] {
        assert_eq!(
            run_c_with_worker_count(source, workers(count)),
            "fault at lane 8\n1\n",
            "host read after fault with {count} workers"
        );
    }
}

#[test]
fn failable_scalar_helper_preserves_the_first_site_at_fixed_1_2_and_7() {
    let source = r#"
@ public
kernel guard(f32 v) → f32 ⇥ string {
    if v + 2.5 ≺ 0.0 { throw "first site: very negative lane" }
    if v ≺ 0.0 { throw "second site: negative lane" }
    return v * 2.0
}
@ public
kernel scale(tensor<f32, [32]> src, mut tensor<f32, [32]> dst) → void ⇥ string {
    for from src at [k] thread lane let v { dst[[k]] ← guard(v) }
}
main {
    let string note ← "main"
    let string suffix ← " allocation"
    let string combined ← note + suffix
    mut tensor<f32, [32]> both ← tf32[32] {}
    mut tensor<f32, [32]> late ← tf32[32] {}
    for range 0 ‥ 32 let k {
        both[[k]] ← (k + 1) ↦ f32
        late[[k]] ← (k + 1) ↦ f32
    }
    both[[5]] ← -3.0
    late[[5]] ← -1.0
    mut tensor<f32, [32]> both_out ← tf32[32] {}
    mut tensor<f32, [32]> late_out ← tf32[32] {}
    do all { scale(both, mut both_out) }
    catch err { print err }
    print both_out[[4]]
    print both_out[[5]]
    do all { scale(late, mut late_out) }
    catch err { print err }
    print late_out[[4]]
    print late_out[[5]]
}
"#;
    for count in [1, 2, 7] {
        assert_eq!(
            run_c_with_worker_count(source, workers(count)),
            "first site: very negative lane\n10.0\n0.0\nsecond site: negative lane\n10.0\n0.0\n",
            "scalar helper fault order with {count} workers"
        );
    }
}

#[test]
fn allocating_lane_fault_text_survives_at_fixed_1_2_and_7_under_sanitizers() {
    let source = r#"
@ public
kernel report(i32 lane) → i32 ⇥ string {
    if lane ≡ 2 { throw "helper fault at lane " + (lane ↦ string) }
    return lane
}
@ public
kernel throwing(tensor<i32, [16]> src) → void ⇥ string {
    for from src at [i] thread lane let v {
        let i32 reported ← report(i)
        if i ≡ 9 { throw "body fault at lane " + (i ↦ string) }
    }
}
main {
    mut tensor<i32, [16]> src ← ti32[16] {}
    for range 0 ‥ 16 let i { src[[i]] ← i }
    do all { throwing(src) }
    catch err { print err }
}
"#;
    for count in [1, 2, 7] {
        assert_eq!(
            run_sanitized_with_worker_count(source, workers(count)),
            "helper fault at lane 2\n",
            "allocated lowest-lane fault text with {count} workers"
        );
    }
}

#[test]
fn range_slice_reads_fold_into_the_base_at_fixed_1_2_and_7() {
    // The corpus program without its vector lines: both range brackets are aliases over
    // `src`, and every read folds into the base's row-major coordinates.
    let source = r#"
@ public
kernel pick(tensor<f32, [4, 8]> src, mut tensor<f32, [4]> out) → void {
    for from out at [i] thread lane let lane_value {
        let _ row ← src[[i, 0 ‥ 8]]
        let _ stepped ← src[[i, 1 ‥ 8 step 2]]
        mut f32 total ← lane_value

        for range 0 ‥ 8 let k {
            total ← total + row[[k]]
        }

        for range 0 ‥ 4 let k {
            total ← total + stepped[[k]]
        }

        out[[i]] ← total
    }
}

main {
    mut tensor<f32, [4, 8]> src ← tf32[4, 8] {}
    mut tensor<f32, [4]> out ← tf32[4] {}

    for range 0 ‥ 4 let i {
        for range 0 ‥ 8 let j {
            src[[i, j]] ← (i * 8 + j) ↦ f32
        }
    }

    pick(src, mut out)

    for range 0 ‥ 4 let i {
        print "§"(out[[i]])
    }
}
"#;
    for count in [1, 2, 7] {
        assert_eq!(
            run_c_with_worker_count(source, workers(count)),
            "44.0\n140.0\n236.0\n332.0\n",
            "range slice reads with {count} workers"
        );
    }
    strict_compile_succeeds("range-slice", &program("range-slice.fab", &inline(source)));
}

#[test]
fn bracket_range_slice_reads_and_vector_locals_match_at_corpus_and_fixed_workers() {
    let corpus = include_str!(
        "../../../corpus/behavior/kernel-launch/bracket-range-slice-reads-in-a-lane-body/main.fab"
    );
    let (_, source_and_oracle) = corpus
        .split_once("+++ faber\n")
        .expect("corpus case has a Faber source section");
    let (source, expected) = source_and_oracle
        .split_once("\n+++ text stdout\n")
        .expect("corpus case has a stdout oracle");
    // Counts 1 and 3 are the corpus recipe; 2 and 7 pin the earlier KS4 matrix.
    for count in [1, 2, 3, 7] {
        assert_eq!(
            run_c_with_worker_count(source, workers(count)),
            expected,
            "corpus range slices and vector locals with {count} workers"
        );
    }
    assert_eq!(
        run_sanitized_with_worker_count(source, workers(2)),
        expected,
        "sanitized corpus range slices and vector locals"
    );
}

#[test]
fn a_dropped_slice_coordinate_is_fit_checked_before_its_temp() {
    // A dropped axis evaluates once into an `int64_t` temp. An exact coordinate is
    // narrowed through `faber_fit_i64`, as every other tensor coordinate is, rather
    // than cast (which would truncate a value outside `i64`).
    let source = r#"
@ public
kernel pick(tensor<f32, [4, 8]> src, mut tensor<f32, [4]> out) → void {
    for from out at [i] thread lane let lane_value {
        let _ row ← src[[(i + 9223372036854775807) - 9223372036854775807, 0 ‥ 8]]
        out[[i]] ← row[[0]]
    }
}
main {
    mut tensor<f32, [4, 8]> src ← tf32[4, 8] {}
    mut tensor<f32, [4]> out ← tf32[4] {}
    pick(src, mut out)
    for range 0 ‥ 4 let i {
        print out[[i]]
    }
}
"#;
    let code = program("dropped-fit.fab", &inline(source));
    assert!(
        code.contains("faber_fit_i64"),
        "a dropped exact coordinate must narrow through fit: {code}"
    );
    for count in [1, 2, 7] {
        assert_eq!(
            run_c_with_worker_count(source, workers(count)),
            "0.0\n0.0\n0.0\n0.0\n",
            "dropped exact coordinate with {count} workers"
        );
    }
}

#[test]
fn nested_range_loop_runs_inside_a_lane_at_fixed_1_2_and_7() {
    // Two writes to the same lane element are allowed: they share one chunk, so the
    // last write wins whatever worker count runs it.
    let source = r#"
@ public
kernel nested(tensor<f32, [4]> src, mut tensor<f32, [4]> out) → void {
    for from src at [i] thread lane let x {
        for range 0 ‥ 2 let r {
            out[[i]] ← x + (r ↦ f32)
        }
    }
}
main {
    mut tensor<f32, [4]> src ← tf32[4] {}
    mut tensor<f32, [4]> out ← tf32[4] {}
    for range 0 ‥ 4 let i {
        src[[i]] ← (i + 1) ↦ f32
    }
    nested(src, mut out)
    for range 0 ‥ 4 let i {
        print out[[i]]
    }
}
"#;
    for count in [1, 2, 7] {
        assert_eq!(
            run_c_with_worker_count(source, workers(count)),
            "2.0\n3.0\n4.0\n5.0\n",
            "nested range loop with {count} workers"
        );
    }
}

#[test]
fn vector_locals_are_by_value_inside_lane_bodies_at_fixed_1_2_and_7() {
    let source = r#"
@ public
kernel vector_local(tensor<f32, [4]> src, mut tensor<f32, [4]> out) → void {
    for from src at [i] thread lane let x {
        let vf32[4] kept ← [0.0, 2.0, 3.0, 4.0] ↦ vector<f32, size 4>
        out[[i]] ← x + kept[1]
    }
}
main {
    mut tensor<f32, [4]> src ← tf32[4] {}
    mut tensor<f32, [4]> out ← tf32[4] {}
    for range 0 ‥ 4 let i { src[[i]] ← (i + 1) ↦ f32 }
    vector_local(src, mut out)
    for range 0 ‥ 4 let i { print out[[i]] }
}
"#;
    for count in [1, 2, 7] {
        assert_eq!(
            run_c_with_worker_count(source, workers(count)),
            "3.0\n4.0\n5.0\n6.0\n",
            "by-value vector local with {count} workers"
        );
    }
}

#[test]
fn lane_kernel_refusals_keep_their_named_reasons() {
    // A write through an alias has no storage to name. The front end refuses the
    // source first on independence, so the lane admission's own refusal is pinned
    // at the proof boundary.
    assert_eq!(
        crate::lane_kernel::alias_write_refusal(),
        LANE_STORE_REFUSAL
    );
    // A range bracket used directly as an expression has no binding to alias
    // through, so it keeps the window refusal.
    assert_eq!(
        rejected(
            r#"
kernel windows(tensor<f32, [4, 8]> src) → void {
    for from src at [i, j] thread lane let x {
        src[[i, 0 ‥ 8]]
    }
}
main { }
"#
        ),
        LANE_WINDOW_REFUSAL
    );
    assert_eq!(
        rejected(
            r#"
kernel with_statement(tensor<f32, [4]> src, mut tensor<f32, [4]> out) → void {
    out[[0]] ← 0.0
    for from src at [i] thread lane let x { out[[i]] ← x }
}
main { }
"#
        ),
        LANE_STATEMENTS_REFUSAL
    );
    assert_eq!(
        rejected(
            r#"
kernel dynamic_vector_lane(tensor<f32, [4]> src) → void {
    for from src at [i] thread lane let x {
        let vf32[4] kept ← [0.0, 2.0, 3.0, 4.0] ↦ vector<f32, size 4>
        for range 0 ‥ 4 let k {
            let f32 selected ← kept[k]
        }
    }
}
main { }
"#
        ),
        LANE_BODY_REFUSAL
    );
    assert_eq!(
        rejected(
            r#"
kernel vector_binary(tensor<f32, [4]> src) → void {
    for from src at [i] thread lane let x {
        let vf32[4] kept ← [0.0, 2.0, 3.0, 4.0] ↦ vector<f32, size 4>
        let vf32[4] result ← kept + kept
    }
}
main { }
"#
        ),
        LANE_BODY_REFUSAL
    );
    assert_eq!(
        rejected(
            r#"
kernel vector_unary(tensor<f32, [4]> src) → void {
    for from src at [i] thread lane let x {
        let vf32[4] kept ← [0.0, 2.0, 3.0, 4.0] ↦ vector<f32, size 4>
        let vf32[4] result ← -kept
    }
}
main { }
"#
        ),
        LANE_BODY_REFUSAL
    );
    assert_eq!(
        rejected(
            r#"
kernel nested(tensor<f32, [4, 8]> src, mut tensor<f32, [4]> out) → void {
    for from out at [i] thread lane let x {
        for from src at [k, j] let y {
            out[[i]] ← x + y
        }
    }
}
main { }
"#
        ),
        LANE_NESTED_LOOP_REFUSAL
    );
}

#[test]
fn grid_kernels_keep_the_grid_protocol() {
    // A grid fold beside a lane loop keeps the grid slice's catch-all refusal, and a
    // plain grid kernel still lowers through the fold helpers.
    assert_eq!(
        rejected(
            r#"
kernel mixed(tensor<f32, [4]> xs, mut tensor<f32, [4]> out) → f32 {
    for from out at [i] thread lane let x { out[[i]] ← x }
    return reduce via sum from xs at [i] thread lane let x { return x }
}
main { }
"#
        ),
        "kernel without a verified C grid-reduction execution plan"
    );
    let source = r#"
@ public
kernel total(tensor<f32, [4]> xs) → f32 {
    return reduce via sum from xs at [i] thread lane let x { return x }
}
main {
    mut tensor<f32, [4]> xs ← tf32[4] {}
    xs[[0]] ← 1.0
    xs[[1]] ← 2.0
    xs[[2]] ← 3.0
    xs[[3]] ← 4.0
    print total(xs)
}
"#;
    assert_eq!(
        run_c_with_worker_count(source, workers(2)),
        "10.0\n",
        "grid kernels are unchanged"
    );
}

#[test]
fn lane_region_needs_the_directive_and_names_its_lane_parameter() {
    // The writing lane kernel from the positive run above, as a translation unit:
    // with the `lane` directive it selects the chunk-pool lane region and names
    // the chunk callback's lane parameter `linear`.
    const BODY: &str = "
@ public
kernel lanes(mut tensor<f32, [4]> out) → void {
    for from out at [i] thread lane let x { out[[i]] ← x + 1.0 }
}
main {
    mut tensor<f32, [4]> out ← tf32[4] {}
    for range 0 ‥ 4 let i { out[[i]] ← (i + 1) ↦ f32 }
    lanes(mut out)
}
";
    let code = program("lane-region-with", &inline(BODY));
    assert!(code.contains("faber_lane_launch("), "{code}");
    assert!(code.contains("faber_lane_chunk_"), "{code}");
    assert_eq!(
        code.matches("for (size_t linear = lo; linear < hi; linear++)")
            .count(),
        1,
        "one lane loop is emitted for one directed region:\n{code}"
    );
    assert!(
        code.contains("for (size_t linear = lo; linear < hi; linear++)"),
        "the chunk callback names its lane parameter `linear`:\n{code}"
    );

    // The same kernel body without the directive has no verified C execution
    // plan: it keeps the named refusal instead of a lane region.
    assert_eq!(
        rejected_construct(
            "lane-region-without",
            &inline(&BODY.replace(" thread lane", "")),
        ),
        "kernel without a verified C grid-reduction execution plan"
    );
}
