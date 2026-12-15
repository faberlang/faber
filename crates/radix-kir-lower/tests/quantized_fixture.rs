//! The portable `Q4_K` fixture of the compression-format migration:
//! versioned packed-weight cases checked into `tests/fixtures/` and consumed
//! here by the Radix side of the comparison harness. The Gradus repository
//! copies the fixture byte-for-byte and compares its block-genus decode
//! against the same pinned outputs within the same stated bound, so the two
//! implementations face identical bytes, shapes and expectations before any
//! deletion is gated. The inputs are `common::quant`'s format-reference
//! blocks; the pinned outputs are the KIR quantized body's oracle results,
//! and the bound is the crate's reduction bound with the K-quant slack.
#![allow(
    clippy::cast_precision_loss,
    reason = "test arithmetic over small shapes"
)]
#[allow(dead_code, reason = "the shared harness serves several test binaries")]
mod common;

use std::path::PathBuf;

use common::quant::dequantize;
use radix_kir::{Determinism, KernelTier, ScalarType, Target};
use radix_kir_lower::quantized::{QuantizedSpec, build};
use radix_kir_oracle::{Buffer, Memory, reduction_within_bound, run};
use radix_mir::abi::PackedStorageLayout as Layout;

/// The K-quant slack of `tests/quantized.rs`: a decoded K-quant subtracts two
/// rounded terms, so the reduction bound's magnitude carries this factor.
const SLACK: f64 = 16.0;

const FORMAT_VERSION: u64 = 1;
const LAYOUT: Layout = Layout::Q4_K;
const LAYOUT_GGML_TYPE_ID: u32 = 12;
const FIXTURE_RELATIVE: &str = "tests/fixtures/issue-606-q4k-v1.json";

/// One fixture case: the shape, and the seed the bytes were drawn with (the
/// bytes themselves are pinned in the fixture; the seed is provenance).
struct CasePlan {
    id: &'static str,
    m: u64,
    k: u64,
    n: u64,
    seed: u64,
}

/// The case set: the single-token row the M == 1 contiguous split serves
/// beside multi-row tiled shapes, a partial last row tile (`m = 9` over
/// 4-row tiles) with a partial column tile (`n = 6` over 2-column tiles), and
/// a one-superblock `K` beside multi-superblock ones so block-offset
/// arithmetic is exercised at more than one row stride.
const CASES: [CasePlan; 4] = [
    CasePlan {
        id: "single_token_k512_n5",
        m: 1,
        k: 512,
        n: 5,
        seed: 0x606_0001,
    },
    CasePlan {
        id: "multi_row_k512_n5",
        m: 3,
        k: 512,
        n: 5,
        seed: 0x606_0002,
    },
    CasePlan {
        id: "tail_rows_k256_n6",
        m: 9,
        k: 256,
        n: 6,
        seed: 0x606_0003,
    },
    CasePlan {
        id: "multi_block_k768_n5",
        m: 2,
        k: 768,
        n: 5,
        seed: 0x606_0004,
    },
];

fn fixture_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(FIXTURE_RELATIVE)
}

fn spec(m: u64, k: u64, n: u64) -> QuantizedSpec {
    QuantizedSpec {
        name: "q".into(),
        layout: LAYOUT,
        m,
        k,
        n,
        left: ("x".into(), ScalarType::F32),
        right: "w".into(),
        output: ("y".into(), ScalarType::F32),
        determinism: Determinism::Bounded,
    }
}

fn hex_bytes(value: &str, what: &str) -> Vec<u8> {
    (0..value.len() / 2)
        .map(|i| {
            u8::from_str_radix(&value[2 * i..2 * i + 2], 16)
                .unwrap_or_else(|e| panic!("{what}: {e}"))
        })
        .collect()
}

fn hex_f32s(value: &str, what: &str) -> Vec<f32> {
    hex_bytes(value, what)
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn hex_f64_bits(value: &str, what: &str) -> f64 {
    assert_eq!(value.len(), 16, "{what}");
    f64::from_bits(u64::from_str_radix(value, 16).unwrap_or_else(|e| panic!("{what}: {e}")))
}

/// The `f64` closed form of every output and the magnitude of the sum it was
/// computed from, both in the fixture's stated order: ascending `j`, output
/// `[m, n]` row-major.
fn closed_form(m: usize, k: usize, n: usize, x: &[f32], weights: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut closed = vec![0.0; m * n];
    let mut magnitude = vec![0.0; m * n];
    for row in 0..m {
        for col in 0..n {
            for j in 0..k {
                let term = f64::from(x[row * k + j]) * weights[col * k + j];
                closed[row * n + col] += term;
                magnitude[row * n + col] += term.abs();
            }
        }
    }
    (closed, magnitude)
}

fn read_fixture() -> serde_json::Value {
    let text = std::fs::read_to_string(fixture_path())
        .unwrap_or_else(|e| panic!("read {}: {e}", fixture_path().display()));
    serde_json::from_str(&text)
        .unwrap_or_else(|e| panic!("parse {}: {e}", fixture_path().display()))
}

#[test]
fn fixture_is_versioned_and_its_case_set_is_complete() {
    let doc = read_fixture();
    assert_eq!(doc["fixture"], "issue-606-q4k");
    assert_eq!(
        doc["format_version"], FORMAT_VERSION,
        "unrecognized fixture version"
    );
    assert_eq!(doc["layout"], "Q4_K");
    assert_eq!(doc["ggml_type_id"], LAYOUT_GGML_TYPE_ID);
    let cases = doc["cases"].as_array().unwrap();
    assert_eq!(
        cases
            .iter()
            .map(|c| c["id"].as_str().unwrap())
            .collect::<Vec<_>>(),
        CASES.iter().map(|c| c.id).collect::<Vec<_>>(),
        "the fixture's case set must match exactly: no missing, extra or reordered cases"
    );
    for (case, plan) in cases.iter().zip(&CASES) {
        assert_eq!(case["m"].as_u64().unwrap(), plan.m, "{}", plan.id);
        assert_eq!(case["k"].as_u64().unwrap(), plan.k, "{}", plan.id);
        assert_eq!(case["n"].as_u64().unwrap(), plan.n, "{}", plan.id);
        let block_bytes = 144_u64;
        assert_eq!(
            case["weights_hex"].as_str().unwrap().len() as u64,
            2 * plan.n * (plan.k / 256) * block_bytes,
            "{}: weights must be the whole packed [n, k] buffer",
            plan.id
        );
        assert_eq!(
            case["activations_hex"].as_str().unwrap().len() as u64,
            2 * plan.m * plan.k * 4,
            "{}: activations must be the whole f32 [m, k] buffer",
            plan.id
        );
        assert_eq!(
            case["expected_output_hex"].as_str().unwrap().len() as u64,
            2 * plan.m * plan.n * 4,
            "{}: expected outputs must be the whole f32 [m, n] buffer",
            plan.id
        );
        assert_eq!(
            case["magnitudes_hex"].as_array().unwrap().len() as u64,
            plan.m * plan.n,
            "{}: one magnitude per output",
            plan.id
        );
    }
}

#[test]
fn fixture_outputs_reproduce_on_the_oracle_and_within_the_stated_bound() {
    let doc = read_fixture();
    assert_eq!(doc["format_version"], FORMAT_VERSION);
    for case in doc["cases"].as_array().unwrap() {
        let id = case["id"].as_str().unwrap();
        let m = case["m"].as_u64().unwrap();
        let k = case["k"].as_u64().unwrap();
        let n = case["n"].as_u64().unwrap();
        let weights_bytes = hex_bytes(case["weights_hex"].as_str().unwrap(), "weights_hex");
        let x = hex_f32s(case["activations_hex"].as_str().unwrap(), "activations_hex");
        let expected = hex_f32s(
            case["expected_output_hex"].as_str().unwrap(),
            "expected_output_hex",
        );
        let magnitudes: Vec<f64> = case["magnitudes_hex"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
            .map(|(i, v)| hex_f64_bits(v.as_str().unwrap(), &format!("{id} magnitude {i}")))
            .collect();

        // The closed form from the pinned bytes: the magnitudes must be
        // bit-identical to the pinned ones, or the stated bound means
        // something else than what the bytes imply.
        let weights_f64 = weights_bytes
            .chunks_exact(144)
            .flat_map(|block| dequantize(LAYOUT, block))
            .collect::<Vec<_>>();
        assert_eq!(weights_f64.len(), (k * n) as usize, "{id}");
        let (closed, magnitude) = closed_form(m as usize, k as usize, n as usize, &x, &weights_f64);
        for (i, (got, pinned)) in magnitude.iter().zip(&magnitudes).enumerate() {
            assert_eq!(got.to_bits(), pinned.to_bits(), "{id} magnitude {i}");
        }

        // The KIR body on the pinned inputs must reproduce the pinned bits
        // exactly, and stay within the stated bound of the closed form.
        let program = build(&spec(m, k, n), &Target::metal(), KernelTier::Default)
            .unwrap_or_else(|e| panic!("{id}: {e}"));
        let mut memory = Memory::new()
            .with_buffer("x", Buffer::from_f32(&x))
            .with_buffer("w", Buffer::from_bytes(ScalarType::U8, weights_bytes))
            .with_buffer("y", Buffer::zeroed(ScalarType::F32, (m * n) as usize));
        run(&program, &mut memory).unwrap_or_else(|e| panic!("{id}: {e}"));
        let got = memory.buffer("y").unwrap().f32s().to_vec();
        assert_eq!(got.len(), expected.len(), "{id}");
        for i in 0..got.len() {
            assert_eq!(
                got[i].to_bits(),
                expected[i].to_bits(),
                "{id} output {i}: the pinned bits must reproduce exactly"
            );
            assert!(
                reduction_within_bound(got[i], closed[i], k as usize, SLACK * magnitude[i]),
                "{id} output {i}: oracle run outside the stated bound"
            );
            assert!(
                reduction_within_bound(expected[i], closed[i], k as usize, SLACK * magnitude[i]),
                "{id} output {i}: pinned bits outside the stated bound"
            );
        }
    }
}
