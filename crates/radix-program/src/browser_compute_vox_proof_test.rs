use radix_browser_compute::browser_compute::*;
use std::f64::consts::PI;
use std::fs;
use std::process::Command;

const SAMPLE_RATE: f64 = 24_000.0;
const FUNDAMENTAL_HZ: f64 = 120.0;
const QUANTUM_SAMPLES: i32 = 128;
const ATOL: f64 = 1e-6;
const RTOL: f64 = 1e-6;

struct VowelSpec {
    name: &'static str,
    freqs: [f64; 3],
    bws: [f64; 3],
}

const FIVE_VOWELS: [VowelSpec; 5] = [
    VowelSpec {
        name: "a",
        freqs: [730.0, 1090.0, 2440.0],
        bws: [60.0, 90.0, 120.0],
    },
    VowelSpec {
        name: "e",
        freqs: [530.0, 1840.0, 2480.0],
        bws: [60.0, 90.0, 120.0],
    },
    VowelSpec {
        name: "i",
        freqs: [270.0, 2290.0, 3010.0],
        bws: [50.0, 90.0, 120.0],
    },
    VowelSpec {
        name: "o",
        freqs: [570.0, 840.0, 2410.0],
        bws: [60.0, 80.0, 120.0],
    },
    VowelSpec {
        name: "u",
        freqs: [300.0, 870.0, 2240.0],
        bws: [50.0, 80.0, 120.0],
    },
];

fn render_vowel_native(spec: &VowelSpec) -> (f64, Vec<f64>) {
    let mut a = [0.0f64; 3];
    let mut b = [0.0f64; 3];
    let mut c = [0.0f64; 3];
    let mut y1 = [0.0f64; 3];
    let mut y2 = [0.0f64; 3];
    for k in 0..3 {
        let r = (-PI * spec.bws[k] / SAMPLE_RATE).exp();
        c[k] = -(r * r);
        b[k] = 2.0 * r * (2.0 * PI * spec.freqs[k] / SAMPLE_RATE).cos();
        a[k] = 1.0 - b[k] - c[k];
    }

    let n = QUANTUM_SAMPLES as usize;
    let mut samples = Vec::with_capacity(n);
    let mut weighted = 0.0f64;
    for i in 0..n {
        let mut x = (2.0 * PI * FUNDAMENTAL_HZ * (i as f64) / SAMPLE_RATE).sin();
        for k in 0..3 {
            let prev1 = y1[k];
            let prev2 = y2[k];
            let y = a[k] * x + b[k] * prev1 + c[k] * prev2;
            y2[k] = prev1;
            y1[k] = y;
            x = y;
        }
        samples.push(x);
        weighted += x * x + x * (1.0 + (i as f64) / (n as f64));
    }
    let raw_sum: f64 = samples.iter().copied().sum();
    (weighted + 0.01 * raw_sum, samples)
}

// --- Minimal standards-compliant WebAssembly binary encoder for test fixtures ---

const VAL_I32: u8 = 0x7F;
const VAL_I64: u8 = 0x7E;
const VAL_F64: u8 = 0x7C;

fn push_u32(out: &mut Vec<u8>, mut v: u32) {
    loop {
        let mut byte = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if v == 0 {
            break;
        }
    }
}

fn push_i32(out: &mut Vec<u8>, mut v: i32) {
    loop {
        let byte = (v & 0x7F) as u8;
        v >>= 7;
        let done = (v == 0 && (byte & 0x40) == 0) || (v == -1 && (byte & 0x40) != 0);
        out.push(if done { byte } else { byte | 0x80 });
        if done {
            break;
        }
    }
}

fn push_str(out: &mut Vec<u8>, s: &str) {
    push_u32(out, s.len() as u32);
    out.extend_from_slice(s.as_bytes());
}

fn push_section(out: &mut Vec<u8>, id: u8, payload: &[u8]) {
    out.push(id);
    push_u32(out, payload.len() as u32);
    out.extend_from_slice(payload);
}

fn push_func_type(out: &mut Vec<u8>, params: &[u8], results: &[u8]) {
    out.push(0x60);
    push_u32(out, params.len() as u32);
    out.extend_from_slice(params);
    push_u32(out, results.len() as u32);
    out.extend_from_slice(results);
}

fn push_func_import(out: &mut Vec<u8>, module: &str, name: &str, type_idx: u32) {
    push_str(out, module);
    push_str(out, name);
    out.push(0x00); // func import
    push_u32(out, type_idx);
}

fn push_f64_const(out: &mut Vec<u8>, value: f64) {
    out.push(0x44);
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_local_get(out: &mut Vec<u8>, idx: u32) {
    out.push(0x20);
    push_u32(out, idx);
}

fn push_local_set(out: &mut Vec<u8>, idx: u32) {
    out.push(0x21);
    push_u32(out, idx);
}

fn push_call(out: &mut Vec<u8>, idx: u32) {
    out.push(0x10);
    push_u32(out, idx);
}

fn push_i32_const(out: &mut Vec<u8>, value: i32) {
    out.push(0x41);
    push_i32(out, value);
}

/// Builds a validated WebAssembly module implementing the 3-formant cascade vowel synthesizer
/// over `faber_rt_v1` host f64 arrays, transcendental scalar math, and `f64_slice_write`.
fn build_vox_five_vowel_wasm() -> Vec<u8> {
    let mut wasm = vec![0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00];

    // Types:
    // 0: (i32) -> (i32)                           array_new
    // 1: (i32, f64) -> (i32)                      array_push_f64
    // 2: (i32, i64) -> (f64)                      array_get_f64
    // 3: (i32, i64, f64) -> ()                    array_set_f64
    // 4: (i32) -> (f64)                           array_sum_f64
    // 5: (f64) -> (f64)                           scalar_math_{exp,cos,sin}
    // 6: (i32, i32) -> (i32)                      f64_slice_write
    // 7: (f64,f64,f64, f64,f64,f64, f64,f64, i32) -> (f64)   render_vowel
    // 8: (i32, i32, i32, i32) -> (i32)            process(output_offset, frames, channels, frame_offset)
    // 9: () -> (f64)                              last_checksum
    let mut types = Vec::new();
    push_u32(&mut types, 10);
    push_func_type(&mut types, &[VAL_I32], &[VAL_I32]);
    push_func_type(&mut types, &[VAL_I32, VAL_F64], &[VAL_I32]);
    push_func_type(&mut types, &[VAL_I32, VAL_I64], &[VAL_F64]);
    push_func_type(&mut types, &[VAL_I32, VAL_I64, VAL_F64], &[]);
    push_func_type(&mut types, &[VAL_I32], &[VAL_F64]);
    push_func_type(&mut types, &[VAL_F64], &[VAL_F64]);
    push_func_type(&mut types, &[VAL_I32, VAL_I32], &[VAL_I32]);
    push_func_type(
        &mut types,
        &[
            VAL_F64, VAL_F64, VAL_F64, VAL_F64, VAL_F64, VAL_F64, VAL_F64, VAL_F64, VAL_I32,
        ],
        &[VAL_F64],
    );
    push_func_type(
        &mut types,
        &[VAL_I32, VAL_I32, VAL_I32, VAL_I32],
        &[VAL_I32],
    );
    push_func_type(&mut types, &[], &[VAL_F64]);
    push_section(&mut wasm, 1, &types);

    // Imports (func indices 0..9):
    const FN_ARRAY_NEW: u32 = 0;
    const FN_ARRAY_PUSH_F64: u32 = 1;
    const FN_ARRAY_GET_F64: u32 = 2;
    const FN_ARRAY_SET_F64: u32 = 3;
    const FN_ARRAY_SUM_F64: u32 = 4;
    const FN_MATH_EXP: u32 = 5;
    const FN_MATH_COS: u32 = 6;
    const FN_MATH_SIN: u32 = 7;
    const FN_F64_SLICE_WRITE: u32 = 8;
    const FN_RENDER_VOWEL: u32 = 9;
    const FN_PROCESS: u32 = 10;
    const FN_LAST_CHECKSUM: u32 = 11;
    const GLOBAL_LAST_CHECKSUM: u32 = 0;
    const GLOBAL_OUT_OFFSET: u32 = 1;

    let mut imports = Vec::new();
    push_u32(&mut imports, 9);
    push_func_import(&mut imports, "faber_rt_v1", "__faber_rt_v1_array_new", 0);
    push_func_import(
        &mut imports,
        "faber_rt_v1",
        "__faber_rt_v1_array_push_f64",
        1,
    );
    push_func_import(
        &mut imports,
        "faber_rt_v1",
        "__faber_rt_v1_array_get_f64",
        2,
    );
    push_func_import(
        &mut imports,
        "faber_rt_v1",
        "__faber_rt_v1_array_set_f64",
        3,
    );
    push_func_import(
        &mut imports,
        "faber_rt_v1",
        "__faber_rt_v1_array_sum_f64",
        4,
    );
    push_func_import(
        &mut imports,
        "faber_rt_v1",
        "__faber_rt_v1_scalar_math_exp",
        5,
    );
    push_func_import(
        &mut imports,
        "faber_rt_v1",
        "__faber_rt_v1_scalar_math_cos",
        5,
    );
    push_func_import(
        &mut imports,
        "faber_rt_v1",
        "__faber_rt_v1_scalar_math_sin",
        5,
    );
    push_func_import(
        &mut imports,
        "faber_rt_v1",
        "__faber_rt_v1_f64_slice_write",
        6,
    );
    push_section(&mut wasm, 2, &imports);

    // Function section: 3 defined functions (render_vowel: 7, process: 8, last_checksum: 9)
    let mut funcs = Vec::new();
    push_u32(&mut funcs, 3);
    push_u32(&mut funcs, 7);
    push_u32(&mut funcs, 8);
    push_u32(&mut funcs, 9);
    push_section(&mut wasm, 3, &funcs);

    // Memory section: 1 page (64 KiB)
    let mut mem = Vec::new();
    push_u32(&mut mem, 1);
    mem.push(0x00); // min-only limits
    push_u32(&mut mem, 1);
    push_section(&mut wasm, 5, &mem);

    // Global section:
    //   0: mut f64 last_checksum = 0.0
    //   1: mut i32 out_offset = 0
    let mut globals = Vec::new();
    push_u32(&mut globals, 2);
    globals.push(VAL_F64);
    globals.push(0x01); // mut
    push_f64_const(&mut globals, 0.0);
    globals.push(0x0B); // end init
    globals.push(VAL_I32);
    globals.push(0x01); // mut
    push_i32_const(&mut globals, 0);
    globals.push(0x0B); // end init
    push_section(&mut wasm, 6, &globals);

    // Export section: `memory`, `render_vowel`, `process`, `last_checksum`
    let mut exports = Vec::new();
    push_u32(&mut exports, 4);
    push_str(&mut exports, "memory");
    exports.push(0x02); // memory
    push_u32(&mut exports, 0);
    push_str(&mut exports, "render_vowel");
    exports.push(0x00); // func
    push_u32(&mut exports, FN_RENDER_VOWEL);
    push_str(&mut exports, "process");
    exports.push(0x00); // func
    push_u32(&mut exports, FN_PROCESS);
    push_str(&mut exports, "last_checksum");
    exports.push(0x00); // func
    push_u32(&mut exports, FN_LAST_CHECKSUM);
    push_section(&mut wasm, 7, &exports);

    // Code section for render_vowel:
    // Params:
    //   0: f1, 1: f2, 2: f3, 3: b1, 4: b2, 5: b3, 6: f0, 7: sr, 8: n
    // Locals:
    //   9..16 (8 x i32): freqs_arr(9), bws_arr(10), a_arr(11), b_arr(12),
    //                    c_arr(13), y1_arr(14), y2_arr(15), samples_arr(16)
    //   17..18 (2 x i32): i(17), k(18)
    //   19..26 (8 x f64): r(19), c_val(20), b_val(21), a_val(22),
    //                     x(23), prev1(24), prev2(25), weighted(26)
    //   27 (1 x f64): y(27)
    let mut body = Vec::new();
    push_u32(&mut body, 2); // 2 local groups
    push_u32(&mut body, 10);
    body.push(VAL_I32);
    push_u32(&mut body, 9);
    body.push(VAL_F64);

    // Allocate 8 arrays
    for local in 9..=16u32 {
        push_i32_const(&mut body, 2); // elemKind = f64
        push_call(&mut body, FN_ARRAY_NEW);
        push_local_set(&mut body, local);
    }

    // Push f1, f2, f3 into freqs_arr(9) and b1, b2, b3 into bws_arr(10)
    for p in 0..3u32 {
        push_local_get(&mut body, 9);
        push_local_get(&mut body, p);
        push_call(&mut body, FN_ARRAY_PUSH_F64);
        body.push(0x1A); // drop

        push_local_get(&mut body, 10);
        push_local_get(&mut body, p + 3);
        push_call(&mut body, FN_ARRAY_PUSH_F64);
        body.push(0x1A); // drop
    }

    // Build resonator coefficients for k = 0..3
    push_i32_const(&mut body, 0);
    push_local_set(&mut body, 18); // k = 0
    body.extend_from_slice(&[0x02, 0x40, 0x03, 0x40]); // block { loop {
    push_local_get(&mut body, 18);
    push_i32_const(&mut body, 3);
    body.push(0x4E); // i32.ge_s
    body.extend_from_slice(&[0x0D, 0x01]); // br_if 1

    // r = exp(-PI * bws[k] / sr)
    push_f64_const(&mut body, -PI);
    push_local_get(&mut body, 10);
    push_local_get(&mut body, 18);
    body.push(0xAC); // i64.extend_i32_s
    push_call(&mut body, FN_ARRAY_GET_F64);
    body.push(0xA2); // f64.mul
    push_local_get(&mut body, 7); // sr
    body.push(0xA3); // f64.div
    push_call(&mut body, FN_MATH_EXP);
    push_local_set(&mut body, 19); // r

    // c_val = -(r * r)
    push_f64_const(&mut body, 0.0);
    push_local_get(&mut body, 19);
    push_local_get(&mut body, 19);
    body.push(0xA2); // f64.mul
    body.push(0xA1); // f64.sub
    push_local_set(&mut body, 20); // c_val

    // b_val = 2.0 * r * cos(2.0 * PI * freqs[k] / sr)
    push_f64_const(&mut body, 2.0);
    push_local_get(&mut body, 19);
    body.push(0xA2); // f64.mul
    push_f64_const(&mut body, 2.0 * PI);
    push_local_get(&mut body, 9);
    push_local_get(&mut body, 18);
    body.push(0xAC);
    push_call(&mut body, FN_ARRAY_GET_F64);
    body.push(0xA2);
    push_local_get(&mut body, 7);
    body.push(0xA3);
    push_call(&mut body, FN_MATH_COS);
    body.push(0xA2);
    push_local_set(&mut body, 21); // b_val

    // a_val = 1.0 - b_val - c_val
    push_f64_const(&mut body, 1.0);
    push_local_get(&mut body, 21);
    body.push(0xA1);
    push_local_get(&mut body, 20);
    body.push(0xA1);
    push_local_set(&mut body, 22); // a_val

    // Push a_val, b_val, c_val, 0.0 (y1), 0.0 (y2)
    for (arr, val_local) in [(11u32, 22u32), (12, 21), (13, 20)] {
        push_local_get(&mut body, arr);
        push_local_get(&mut body, val_local);
        push_call(&mut body, FN_ARRAY_PUSH_F64);
        body.push(0x1A);
    }
    for arr in [14u32, 15] {
        push_local_get(&mut body, arr);
        push_f64_const(&mut body, 0.0);
        push_call(&mut body, FN_ARRAY_PUSH_F64);
        body.push(0x1A);
    }

    // k = k + 1; br 0
    push_local_get(&mut body, 18);
    push_i32_const(&mut body, 1);
    body.push(0x6A);
    push_local_set(&mut body, 18);
    body.extend_from_slice(&[0x0C, 0x00]); // br 0
    body.extend_from_slice(&[0x0B, 0x0B]); // end loop, end block

    // Sample loop: i = 0..n
    push_i32_const(&mut body, 0);
    push_local_set(&mut body, 17); // i = 0
    push_f64_const(&mut body, 0.0);
    push_local_set(&mut body, 26); // weighted = 0.0

    body.extend_from_slice(&[0x02, 0x40, 0x03, 0x40]); // block { loop {
    push_local_get(&mut body, 17);
    push_local_get(&mut body, 8); // n
    body.push(0x4E); // i32.ge_s
    body.extend_from_slice(&[0x0D, 0x01]); // br_if 1

    // x = sin(2.0 * PI * f0 * f64(i) / sr)
    push_f64_const(&mut body, 2.0 * PI);
    push_local_get(&mut body, 6); // f0
    body.push(0xA2);
    push_local_get(&mut body, 17);
    body.push(0xB7); // f64.convert_i32_s
    body.push(0xA2);
    push_local_get(&mut body, 7); // sr
    body.push(0xA3);
    push_call(&mut body, FN_MATH_SIN);
    push_local_set(&mut body, 23); // x

    // Inner formant cascade k = 0..3
    push_i32_const(&mut body, 0);
    push_local_set(&mut body, 18); // k = 0
    body.extend_from_slice(&[0x02, 0x40, 0x03, 0x40]); // block { loop {
    push_local_get(&mut body, 18);
    push_i32_const(&mut body, 3);
    body.push(0x4E);
    body.extend_from_slice(&[0x0D, 0x01]);

    // prev1 = y1[k]; prev2 = y2[k]
    push_local_get(&mut body, 14);
    push_local_get(&mut body, 18);
    body.push(0xAC);
    push_call(&mut body, FN_ARRAY_GET_F64);
    push_local_set(&mut body, 24);

    push_local_get(&mut body, 15);
    push_local_get(&mut body, 18);
    body.push(0xAC);
    push_call(&mut body, FN_ARRAY_GET_F64);
    push_local_set(&mut body, 25);

    // y = a[k] * x + b[k] * prev1 + c[k] * prev2
    push_local_get(&mut body, 11);
    push_local_get(&mut body, 18);
    body.push(0xAC);
    push_call(&mut body, FN_ARRAY_GET_F64);
    push_local_get(&mut body, 23);
    body.push(0xA2);

    push_local_get(&mut body, 12);
    push_local_get(&mut body, 18);
    body.push(0xAC);
    push_call(&mut body, FN_ARRAY_GET_F64);
    push_local_get(&mut body, 24);
    body.push(0xA2);
    body.push(0xA0);

    push_local_get(&mut body, 13);
    push_local_get(&mut body, 18);
    body.push(0xAC);
    push_call(&mut body, FN_ARRAY_GET_F64);
    push_local_get(&mut body, 25);
    body.push(0xA2);
    body.push(0xA0);
    push_local_set(&mut body, 27); // y

    // y2[k] = prev1; y1[k] = y; x = y
    push_local_get(&mut body, 15);
    push_local_get(&mut body, 18);
    body.push(0xAC);
    push_local_get(&mut body, 24);
    push_call(&mut body, FN_ARRAY_SET_F64);

    push_local_get(&mut body, 14);
    push_local_get(&mut body, 18);
    body.push(0xAC);
    push_local_get(&mut body, 27);
    push_call(&mut body, FN_ARRAY_SET_F64);

    push_local_get(&mut body, 27);
    push_local_set(&mut body, 23);

    // k += 1; br 0
    push_local_get(&mut body, 18);
    push_i32_const(&mut body, 1);
    body.push(0x6A);
    push_local_set(&mut body, 18);
    body.extend_from_slice(&[0x0C, 0x00]);
    body.extend_from_slice(&[0x0B, 0x0B]);

    // samples.push(x)
    push_local_get(&mut body, 16);
    push_local_get(&mut body, 23);
    push_call(&mut body, FN_ARRAY_PUSH_F64);
    body.push(0x1A);

    // weighted += x * x + x * (1.0 + f64(i) / f64(n))
    push_local_get(&mut body, 26);
    push_local_get(&mut body, 23);
    push_local_get(&mut body, 23);
    body.push(0xA2);
    push_local_get(&mut body, 23);
    push_f64_const(&mut body, 1.0);
    push_local_get(&mut body, 17);
    body.push(0xB7);
    push_local_get(&mut body, 8);
    body.push(0xB7);
    body.push(0xA3);
    body.push(0xA0);
    body.push(0xA2);
    body.push(0xA0);
    body.push(0xA0);
    push_local_set(&mut body, 26);

    // i += 1; br 0
    push_local_get(&mut body, 17);
    push_i32_const(&mut body, 1);
    body.push(0x6A);
    push_local_set(&mut body, 17);
    body.extend_from_slice(&[0x0C, 0x00]);
    body.extend_from_slice(&[0x0B, 0x0B]);

    // Write f64 PCM slice to linear memory at GLOBAL_OUT_OFFSET
    push_local_get(&mut body, 16);
    body.push(0x23); // global.get
    push_u32(&mut body, GLOBAL_OUT_OFFSET);
    push_call(&mut body, FN_F64_SLICE_WRITE);
    body.push(0x1A); // drop count

    // Return weighted + 0.01 * array_sum_f64(samples)
    push_local_get(&mut body, 26);
    push_f64_const(&mut body, 0.01);
    push_local_get(&mut body, 16);
    push_call(&mut body, FN_ARRAY_SUM_F64);
    body.push(0xA2);
    body.push(0xA0);
    body.push(0x0B); // end render_vowel

    // AudioWorklet process(output_offset: i32, frame_count: i32, _channels: i32, frame_offset: i32) -> i32
    // Renders vowel idx = frame_offset / frame_count into output_offset via f64_slice_write,
    // stores the exact f64 render checksum into GLOBAL_LAST_CHECKSUM, and returns 1 for vowels
    // 0..4 or 0 after the fifth vowel (or -1 if idx is out of range).
    let mut proc_body = Vec::new();
    push_u32(&mut proc_body, 1); // 1 local group
    push_u32(&mut proc_body, 1);
    proc_body.push(VAL_I32); // local 4 = vowel_idx

    // vowel_idx = frame_offset / frame_count
    push_local_get(&mut proc_body, 3);
    push_local_get(&mut proc_body, 1);
    proc_body.push(0x6D); // i32.div_s
    push_local_set(&mut proc_body, 4);

    // GLOBAL_OUT_OFFSET = output_offset
    push_local_get(&mut proc_body, 0);
    proc_body.push(0x24); // global.set
    push_u32(&mut proc_body, GLOBAL_OUT_OFFSET);

    for (idx, spec) in FIVE_VOWELS.iter().enumerate() {
        push_local_get(&mut proc_body, 4);
        push_i32_const(&mut proc_body, idx as i32);
        proc_body.push(0x46); // i32.eq
        proc_body.extend_from_slice(&[0x04, 0x40]); // if void
        for &f in &spec.freqs {
            push_f64_const(&mut proc_body, f);
        }
        for &b in &spec.bws {
            push_f64_const(&mut proc_body, b);
        }
        push_f64_const(&mut proc_body, FUNDAMENTAL_HZ);
        push_f64_const(&mut proc_body, SAMPLE_RATE);
        push_local_get(&mut proc_body, 1); // frame_count
        push_call(&mut proc_body, FN_RENDER_VOWEL);
        proc_body.push(0x24); // global.set GLOBAL_LAST_CHECKSUM
        push_u32(&mut proc_body, GLOBAL_LAST_CHECKSUM);
        push_i32_const(&mut proc_body, 0);
        proc_body.push(0x24); // reset GLOBAL_OUT_OFFSET = 0
        push_u32(&mut proc_body, GLOBAL_OUT_OFFSET);
        push_i32_const(
            &mut proc_body,
            if idx + 1 < FIVE_VOWELS.len() { 1 } else { 0 },
        );
        proc_body.push(0x0F); // return
        proc_body.push(0x0B); // end if
    }

    push_i32_const(&mut proc_body, 0);
    proc_body.push(0x24);
    push_u32(&mut proc_body, GLOBAL_OUT_OFFSET);
    push_i32_const(&mut proc_body, -1);
    proc_body.push(0x0B); // end process

    // last_checksum() -> f64
    let mut last_body = Vec::new();
    push_u32(&mut last_body, 0); // 0 locals
    last_body.push(0x23); // global.get GLOBAL_LAST_CHECKSUM
    push_u32(&mut last_body, GLOBAL_LAST_CHECKSUM);
    last_body.push(0x0B); // end last_checksum

    let mut code = Vec::new();
    push_u32(&mut code, 3);
    push_u32(&mut code, body.len() as u32);
    code.extend_from_slice(&body);
    push_u32(&mut code, proc_body.len() as u32);
    code.extend_from_slice(&proc_body);
    push_u32(&mut code, last_body.len() as u32);
    code.extend_from_slice(&last_body);
    push_section(&mut wasm, 10, &code);

    wasmparser::Validator::new()
        .validate_all(&wasm)
        .expect("vox five-vowel wasm fixture must validate");
    wasm
}

fn build_import_probe_wasm(
    func_imports: &[(&str, &str)],
    global_import: Option<(&str, &str)>,
) -> Vec<u8> {
    let mut wasm = vec![0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00];

    let mut types = Vec::new();
    push_u32(&mut types, 1);
    push_func_type(&mut types, &[], &[]);
    push_section(&mut wasm, 1, &types);

    let total = func_imports.len() + usize::from(global_import.is_some());
    let mut imports = Vec::new();
    push_u32(&mut imports, total as u32);
    for (module, name) in func_imports {
        push_func_import(&mut imports, module, name, 0);
    }
    if let Some((module, name)) = global_import {
        push_str(&mut imports, module);
        push_str(&mut imports, name);
        imports.push(0x03); // global
        imports.push(VAL_I32);
        imports.push(0x00); // immutable
    }
    push_section(&mut wasm, 2, &imports);

    wasmparser::Validator::new()
        .validate_all(&wasm)
        .expect("import probe wasm fixture must validate");
    wasm
}

fn build_qstack_probe_wasm() -> Vec<u8> {
    let mut wasm = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
    let mut types = Vec::new();
    push_u32(&mut types, 5);
    push_func_type(&mut types, &[VAL_I32, VAL_I32, VAL_I32], &[VAL_I32]);
    push_func_type(&mut types, &[VAL_I32, VAL_I64], &[]);
    push_func_type(&mut types, &[VAL_I32, VAL_I64], &[VAL_F64]);
    push_func_type(&mut types, &[VAL_I64], &[VAL_I32]);
    push_func_type(&mut types, &[VAL_I32, VAL_I32], &[VAL_I32]);
    push_section(&mut wasm, 1, &types);
    let mut imports = Vec::new();
    push_u32(&mut imports, 6);
    for (name, ty) in [
        ("__faber_rt_v1_qstack_new", 0),
        ("__faber_rt_v1_qstack_push", 1),
        ("__faber_rt_v1_array_get_f64", 2),
        ("__faber_rt_v1_text_from_i64", 3),
        ("__faber_rt_v1_text_join_list", 4),
        ("__faber_rt_v1_text_eq", 4),
    ] {
        push_func_import(&mut imports, "faber_rt_v1", name, ty);
    }
    push_section(&mut wasm, 2, &imports);
    let mut exports = Vec::new();
    push_u32(&mut exports, 6);
    for (index, name) in ["new", "push", "get", "text", "join", "text_eq"]
        .iter()
        .enumerate()
    {
        push_str(&mut exports, name);
        exports.push(0x00);
        push_u32(&mut exports, index as u32);
    }
    push_section(&mut wasm, 7, &exports);
    wasmparser::Validator::new().validate_all(&wasm).unwrap();
    wasm
}

fn build_runtime_bounds_probe_wasm() -> Vec<u8> {
    let mut wasm = vec![0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00];

    // 0: (i32) -> (i32)             array_new / option_none
    // 1: (i32, f64) -> (i32)        array_push_f64
    // 2: (i32, i64) -> (f64)        array_get_f64
    // 3: (i32, i32) -> (i32)        f64_slice_write / text_from_mem
    // 4: (i32) -> (i32)             test_slice_write(offset)
    // 5: (i64) -> (f64)             test_oob_get(idx)
    // 6: () -> (f64)                test_wrong_handle_kind()
    let mut types = Vec::new();
    push_u32(&mut types, 7);
    push_func_type(&mut types, &[VAL_I32], &[VAL_I32]);
    push_func_type(&mut types, &[VAL_I32, VAL_F64], &[VAL_I32]);
    push_func_type(&mut types, &[VAL_I32, VAL_I64], &[VAL_F64]);
    push_func_type(&mut types, &[VAL_I32, VAL_I32], &[VAL_I32]);
    push_func_type(&mut types, &[VAL_I32], &[VAL_I32]);
    push_func_type(&mut types, &[VAL_I64], &[VAL_F64]);
    push_func_type(&mut types, &[], &[VAL_F64]);
    push_section(&mut wasm, 1, &types);

    // Imports (func indices 0..6):
    // 0: array_new, 1: array_push_f64, 2: array_get_f64, 3: f64_slice_write,
    // 4: text_from_mem, 5: option_none
    let mut imports = Vec::new();
    push_u32(&mut imports, 6);
    push_func_import(&mut imports, "faber_rt_v1", "__faber_rt_v1_array_new", 0);
    push_func_import(
        &mut imports,
        "faber_rt_v1",
        "__faber_rt_v1_array_push_f64",
        1,
    );
    push_func_import(
        &mut imports,
        "faber_rt_v1",
        "__faber_rt_v1_array_get_f64",
        2,
    );
    push_func_import(
        &mut imports,
        "faber_rt_v1",
        "__faber_rt_v1_f64_slice_write",
        3,
    );
    push_func_import(
        &mut imports,
        "faber_rt_v1",
        "__faber_rt_v1_text_from_mem",
        3,
    );
    push_func_import(&mut imports, "faber_rt_v1", "__faber_rt_v1_option_none", 0);
    push_section(&mut wasm, 2, &imports);

    let mut funcs = Vec::new();
    push_u32(&mut funcs, 4);
    push_u32(&mut funcs, 4); // func 6: test_slice_write
    push_u32(&mut funcs, 5); // func 7: test_oob_get
    push_u32(&mut funcs, 3); // func 8: test_text_oob
    push_u32(&mut funcs, 6); // func 9: test_wrong_handle_kind
    push_section(&mut wasm, 3, &funcs);

    let mut mem = Vec::new();
    push_u32(&mut mem, 1);
    mem.push(0x00);
    push_u32(&mut mem, 1);
    push_section(&mut wasm, 5, &mem);

    let mut exports = Vec::new();
    push_u32(&mut exports, 5);
    push_str(&mut exports, "memory");
    exports.push(0x02);
    push_u32(&mut exports, 0);
    push_str(&mut exports, "test_slice_write");
    exports.push(0x00);
    push_u32(&mut exports, 6);
    push_str(&mut exports, "test_oob_get");
    exports.push(0x00);
    push_u32(&mut exports, 7);
    push_str(&mut exports, "test_text_oob");
    exports.push(0x00);
    push_u32(&mut exports, 8);
    push_str(&mut exports, "test_wrong_handle_kind");
    exports.push(0x00);
    push_u32(&mut exports, 9);
    push_section(&mut wasm, 7, &exports);

    // func 6: test_slice_write(offset: i32) -> i32
    let mut b0 = Vec::new();
    push_u32(&mut b0, 1);
    push_u32(&mut b0, 1);
    b0.push(VAL_I32); // local 1 = arr
    push_i32_const(&mut b0, 2);
    push_call(&mut b0, 0);
    push_local_set(&mut b0, 1);
    push_local_get(&mut b0, 1);
    push_f64_const(&mut b0, 1.5);
    push_call(&mut b0, 1);
    b0.push(0x1A);
    push_local_get(&mut b0, 1);
    push_local_get(&mut b0, 0);
    push_call(&mut b0, 3);
    b0.push(0x0B);

    // func 7: test_oob_get(idx: i64) -> f64
    let mut b1 = Vec::new();
    push_u32(&mut b1, 1);
    push_u32(&mut b1, 1);
    b1.push(VAL_I32); // local 1 = arr
    push_i32_const(&mut b1, 2);
    push_call(&mut b1, 0);
    push_local_set(&mut b1, 1);
    push_local_get(&mut b1, 1);
    push_f64_const(&mut b1, 3.25);
    push_call(&mut b1, 1);
    b1.push(0x1A);
    push_local_get(&mut b1, 1);
    push_local_get(&mut b1, 0);
    push_call(&mut b1, 2);
    b1.push(0x0B);

    // func 8: test_text_oob(ptr: i32, len: i32) -> i32
    let mut b2 = Vec::new();
    push_u32(&mut b2, 0);
    push_local_get(&mut b2, 0);
    push_local_get(&mut b2, 1);
    push_call(&mut b2, 4);
    b2.push(0x0B);

    // func 9: test_wrong_handle_kind() -> f64
    let mut b3 = Vec::new();
    push_u32(&mut b3, 0);
    push_i32_const(&mut b3, 0);
    push_call(&mut b3, 5); // option_none -> handle of kind "option"
    b3.push(0x42); // i64.const 0
    b3.push(0x00);
    push_call(&mut b3, 2); // array_get_f64(optH, 0n) -> kind mismatch diagnostic
    b3.push(0x0B);

    let mut code = Vec::new();
    push_u32(&mut code, 4);
    push_u32(&mut code, b0.len() as u32);
    code.extend_from_slice(&b0);
    push_u32(&mut code, b1.len() as u32);
    code.extend_from_slice(&b1);
    push_u32(&mut code, b2.len() as u32);
    code.extend_from_slice(&b2);
    push_u32(&mut code, b3.len() as u32);
    code.extend_from_slice(&b3);
    push_section(&mut wasm, 10, &code);

    wasmparser::Validator::new()
        .validate_all(&wasm)
        .expect("runtime bounds probe wasm fixture must validate");
    wasm
}

#[test]
fn vox_five_vowel_f64_array_page_and_worklet_checksum_parity() {
    let wasm_bytes = build_vox_five_vowel_wasm();
    let assets = render_browser_compute(Some(&["vox.wasm".into()])).unwrap();

    let dir = tempfile::tempdir().expect("temp dir");
    fs::write(dir.path().join("browser.mjs"), assets.host).unwrap();
    fs::write(dir.path().join("compute.mjs"), &assets.page).unwrap();
    fs::write(dir.path().join("worklet.mjs"), assets.worklet).unwrap();
    fs::write(dir.path().join("vox.wasm"), &wasm_bytes).unwrap();

    let runner = r#"
import fs from 'node:fs';
import assert from 'node:assert/strict';
import { loadCompute, createComputeWorklet } from './compute.mjs';

const wasmBytes = fs.readFileSync(new URL('./vox.wasm', import.meta.url));
const vowels = [
  { name: 'a', freqs: [730, 1090, 2440], bws: [60, 90, 120] },
  { name: 'e', freqs: [530, 1840, 2480], bws: [60, 90, 120] },
  { name: 'i', freqs: [270, 2290, 3010], bws: [50, 90, 120] },
  { name: 'o', freqs: [570, 840, 2410], bws: [60, 80, 120] },
  { name: 'u', freqs: [300, 870, 2240], bws: [50, 80, 120] },
];

let fetchCalls = 0;
let compileCalls = 0;
const origCompile = WebAssembly.compile;
WebAssembly.compile = async (bytes) => {
  compileCalls += 1;
  return origCompile(bytes);
};
globalThis.fetch = async (url) => {
  fetchCalls += 1;
  assert.ok(String(url).endsWith('/vox.wasm'), `unexpected fetch url: ${url}`);
  return {
    ok: true,
    status: 200,
    arrayBuffer: async () => wasmBytes.buffer.slice(wasmBytes.byteOffset, wasmBytes.byteOffset + wasmBytes.byteLength),
  };
};

// 1. Page host execution via generated compute.mjs loadCompute -> instantiateFaber
const pageInst = await loadCompute('vox.wasm');
assert.equal(fetchCalls, 1);
assert.equal(compileCalls, 1);
const pageResults = [];
for (const v of vowels) {
  const checksum = pageInst.exports.render_vowel(
    v.freqs[0], v.freqs[1], v.freqs[2],
    v.bws[0], v.bws[1], v.bws[2],
    120.0, 24000.0, 128
  );
  const pcm = Array.from(new Float64Array(pageInst.exports.memory.buffer, 0, 128));
  pageResults.push({ name: v.name, checksum, pcm });
}

// 2. Worklet host execution via generated compute.mjs createComputeWorklet + worklet.mjs FaberCompute.process()
const registered = new Map();
let activeProcessor = null;
globalThis.AudioWorkletProcessor = class {
  constructor() {
    this.port = {
      postMessage: (msg) => {
        if (this._node?.port?.onmessage) {
          this._node.port.onmessage({ data: msg });
        } else {
          this._queued.push(msg);
        }
      },
    };
    this._queued = [];
  }
};
globalThis.registerProcessor = (name, cls) => registered.set(name, cls);
globalThis.AudioWorkletNode = class {
  constructor(_ctx, name, options) {
    const Processor = registered.get(name);
    if (!Processor) throw new Error(`missing worklet processor: ${name}`);
    this.listeners = new Map();
    this.port = {};
    Object.defineProperty(this.port, 'onmessage', {
      set: (fn) => {
        this._onmessage = fn;
        for (const msg of this._proc._queued.splice(0)) fn({ data: msg });
      },
      get: () => this._onmessage,
    });
    this._proc = new Processor(options);
    this._proc._node = this;
    activeProcessor = this._proc;
  }
  addEventListener(type, fn) {
    this.listeners.set(type, fn);
  }
};

const audioContext = {
  audioWorklet: {
    addModule: async (url) => {
      await import(String(url));
    },
  },
};

const diagnostics = [];
await createComputeWorklet(
  audioContext,
  'vox.wasm',
  (d) => diagnostics.push(d),
  { sampleFormat: 'f64', outputOffset: 1024 }
);
assert.equal(diagnostics.length, 0);
assert.equal(fetchCalls, 2);
assert.equal(compileCalls, 2);

const workletResults = [];
const fetchBeforeProcess = fetchCalls;
const compileBeforeProcess = compileCalls;
for (let idx = 0; idx < vowels.length; idx++) {
  const outF32 = new Float32Array(128);
  const keepAlive = activeProcessor.process([], [[outF32]]);
  assert.equal(keepAlive, idx + 1 < vowels.length);
  const checksum = activeProcessor.compute.exports.last_checksum();
  const pcm = Array.from(new Float64Array(activeProcessor.compute.exports.memory.buffer, 1024, 128));
  const outSamples = Array.from(outF32);
  let f32Weighted = 0.0;
  let f32Sum = 0.0;
  for (let i = 0; i < 128; i++) {
    const x = outSamples[i];
    f32Weighted += x * x + x * (1.0 + i / 128);
    f32Sum += x;
  }
  workletResults.push({
    name: vowels[idx].name,
    checksum,
    f32Checksum: f32Weighted + 0.01 * f32Sum,
    pcm,
    outSamples,
    frameOffset: activeProcessor.frameOffset,
  });
}
assert.equal(fetchCalls, fetchBeforeProcess, 'process() must not fetch');
assert.equal(compileCalls, compileBeforeProcess, 'process() must not compile');
assert.equal(activeProcessor.frameOffset, 128 * vowels.length);

process.stdout.write(JSON.stringify({ page: pageResults, worklet: workletResults }));
"#;
    let runner_path = dir.path().join("run.mjs");
    fs::write(&runner_path, runner).unwrap();

    let output = Command::new("node")
        .arg(&runner_path)
        .current_dir(dir.path())
        .output()
        .expect("run node");
    assert!(
        output.status.success(),
        "node runner failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let parsed: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("valid JSON output from browser host");

    let mut native_total = 0.0f64;
    let mut page_total = 0.0f64;
    let mut worklet_total = 0.0f64;
    let mut worklet_f32_total = 0.0f64;

    for (idx, spec) in FIVE_VOWELS.iter().enumerate() {
        let (native_checksum, native_pcm) = render_vowel_native(spec);
        native_total += native_checksum;

        for (mode, total_acc) in [("page", &mut page_total), ("worklet", &mut worklet_total)] {
            let entry = &parsed[mode][idx];
            assert_eq!(entry["name"].as_str(), Some(spec.name));
            let got_checksum = entry["checksum"].as_f64().expect("f64 checksum");
            *total_acc += got_checksum;

            let diff = (got_checksum - native_checksum).abs();
            let tol = ATOL.max(RTOL * got_checksum.abs().max(native_checksum.abs()));
            assert!(
                diff <= tol,
                "{mode} vowel /{}/ checksum mismatch: got {got_checksum}, native {native_checksum}, diff {diff} > tol {tol}",
                spec.name
            );

            let got_pcm = entry["pcm"].as_array().expect("pcm array");
            assert_eq!(got_pcm.len(), native_pcm.len());
            for (s_idx, (&exp, got_v)) in native_pcm.iter().zip(got_pcm.iter()).enumerate() {
                let got = got_v.as_f64().expect("f64 sample");
                let sample_diff = (got - exp).abs();
                assert!(
                    sample_diff <= 1e-12,
                    "{mode} vowel /{}/ sample {s_idx} mismatch: got {got}, native {exp}, diff {sample_diff}",
                    spec.name
                );
            }
        }

        let worklet_entry = &parsed["worklet"][idx];
        assert_eq!(
            worklet_entry["frameOffset"].as_u64(),
            Some(((idx + 1) * QUANTUM_SAMPLES as usize) as u64)
        );
        let got_f32_checksum = worklet_entry["f32Checksum"]
            .as_f64()
            .expect("f32 quantum checksum");
        worklet_f32_total += got_f32_checksum;
        let f32_diff = (got_f32_checksum - native_checksum).abs();
        let f32_tol = 1e-4_f64.max(1e-5 * native_checksum.abs());
        assert!(
            f32_diff <= f32_tol,
            "worklet AudioWorklet Float32Array vowel /{}/ checksum mismatch: got {got_f32_checksum}, native {native_checksum}, diff {f32_diff} > tol {f32_tol}",
            spec.name
        );
        let out_samples = worklet_entry["outSamples"]
            .as_array()
            .expect("f32 output samples");
        assert_eq!(out_samples.len(), native_pcm.len());
        for (s_idx, (&exp, got_v)) in native_pcm.iter().zip(out_samples.iter()).enumerate() {
            let got = got_v.as_f64().expect("f32 output sample");
            let exp_f32 = exp as f32 as f64;
            let sample_diff = (got - exp_f32).abs();
            assert!(
                sample_diff <= 1e-12,
                "worklet AudioWorklet Float32Array vowel /{}/ sample {s_idx} mismatch: got {got}, expected f32(native) {exp_f32}, diff {sample_diff}",
                spec.name
            );
        }
    }

    for (mode, got_total) in [("page", page_total), ("worklet", worklet_total)] {
        let diff = (got_total - native_total).abs();
        let tol = ATOL.max(RTOL * got_total.abs().max(native_total.abs()));
        assert!(
            diff <= tol,
            "{mode} five-vowel aggregate checksum mismatch: got {got_total}, native {native_total}, diff {diff} > tol {tol}"
        );
    }
    let f32_total_diff = (worklet_f32_total - native_total).abs();
    let f32_total_tol = 1e-4_f64.max(1e-5 * native_total.abs());
    assert!(
        f32_total_diff <= f32_total_tol,
        "worklet AudioWorklet Float32Array aggregate checksum mismatch: got {worklet_f32_total}, native {native_total}, diff {f32_total_diff} > tol {f32_total_tol}"
    );
    assert_eq!(
        page_total.to_bits(),
        worklet_total.to_bits(),
        "page and worklet host renders must agree bit-for-bit"
    );
}

#[test]
fn vox_five_vowel_faber_corpus_executes_and_matches_native_and_browser_host() {
    const CHILD_ENV: &str = "FABER_VOX_FIVE_VOWEL_CORPUS_CHILD";
    let case_path = std::path::PathBuf::from(format!(
        "{}/../../corpus/behavior/vox-five-vowel-f64-array/main.fab",
        env!("CARGO_MANIFEST_DIR")
    ));

    if std::env::var(CHILD_ENV).is_ok() {
        use faber_cli::package::{
            self, DeviceChoice, HostRunRouting, KernelPolicy, mir::CpuDeviceShape,
        };
        package::register_clif_runtime();
        let kernel = KernelPolicy::default();
        let (config, pack) =
            package::config_with_locale(radix_module::Target::MirClif, &case_path, None, None)
                .unwrap_or_else(|diagnostic| panic!("vox corpus config: {diagnostic:?}"));
        package::cmd_run_clif_jit(
            &case_path,
            None,
            None,
            kernel,
            Some((kernel.apply(config, Some(&case_path)), pack)),
            DeviceChoice::Cpu.selection(),
            CpuDeviceShape::default(),
            false,
            HostRunRouting::default(),
            &[],
            None,
            Default::default(),
        );
        panic!("vox corpus returned without executing");
    }

    let source = fs::read_to_string(&case_path).expect("vox corpus case readable");
    let (_, golden_rest) = source
        .split_once("+++ text stdout\n")
        .expect("vox corpus stdout golden");
    let golden = golden_rest
        .split_once("\n+++ ")
        .map_or(golden_rest, |(body, _)| body)
        .trim();

    let exe = std::env::current_exe().expect("test binary path");
    let output = Command::new(exe)
        .env(CHILD_ENV, "1")
        .arg("--exact")
        .arg("browser_compute_vox_proof_test::vox_five_vowel_faber_corpus_executes_and_matches_native_and_browser_host")
        .arg("--nocapture")
        .output()
        .expect("spawn vox corpus child");
    assert!(
        output.status.success(),
        "vox corpus child failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let program_stdout = String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter(|line| {
            !line.is_empty()
                && !line.starts_with("running ")
                && !line.starts_with("test ")
                && !line.starts_with("test result:")
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert_eq!(
        program_stdout, golden,
        "Faber CLIF-JIT five-vowel output must match corpus stdout golden"
    );

    let mut native_lines = Vec::new();
    let mut native_total = 0.0f64;
    for spec in &FIVE_VOWELS {
        let (checksum, _) = render_vowel_native(spec);
        native_total += checksum;
        native_lines.push(format!(
            "{}={}",
            spec.name,
            (checksum * 1_000_000.0).round() as i64
        ));
    }
    native_lines.push(format!(
        "total={}",
        (native_total * 1_000_000.0).round() as i64
    ));
    assert_eq!(
        program_stdout,
        native_lines.join("\n"),
        "Faber CLIF-JIT five-vowel output must match native Rust f64 render checksums"
    );
}

#[test]
fn browser_host_instantiation_and_runtime_failures_are_diagnosable() {
    let assets = render_browser_compute(Some(&["probe.wasm".into()])).unwrap();
    let dir = tempfile::tempdir().expect("temp dir");
    fs::write(dir.path().join("browser.mjs"), assets.host).unwrap();
    fs::write(dir.path().join("compute.mjs"), &assets.page).unwrap();
    fs::write(dir.path().join("worklet.mjs"), assets.worklet).unwrap();

    fs::write(
        dir.path().join("missing_multi.wasm"),
        build_import_probe_wasm(
            &[
                ("faber_rt_v1", "__faber_rt_v1_no_such_a"),
                ("faber_rt_v1", "__faber_rt_v1_no_such_b"),
            ],
            None,
        ),
    )
    .unwrap();
    fs::write(
        dir.path().join("proto_imports.wasm"),
        build_import_probe_wasm(
            &[("faber_rt_v1", "toString"), ("faber_rt_v1", "__proto__")],
            None,
        ),
    )
    .unwrap();
    fs::write(
        dir.path().join("missing_seam.wasm"),
        build_import_probe_wasm(&[("tela", "audio.play")], None),
    )
    .unwrap();
    fs::write(
        dir.path().join("disallowed_seam.wasm"),
        build_import_probe_wasm(&[("tela", "dom.eval")], None),
    )
    .unwrap();
    fs::write(
        dir.path().join("unknown_module.wasm"),
        build_import_probe_wasm(&[("env", "mystery")], None),
    )
    .unwrap();
    fs::write(
        dir.path().join("non_func.wasm"),
        build_import_probe_wasm(&[], Some(("env", "bad_global"))),
    )
    .unwrap();
    fs::write(
        dir.path().join("bounds.wasm"),
        build_runtime_bounds_probe_wasm(),
    )
    .unwrap();

    fs::write(dir.path().join("qstack.wasm"), build_qstack_probe_wasm()).unwrap();

    let runner = r#"
import fs from 'node:fs';
import assert from 'node:assert/strict';
import { instantiateFaber } from './browser.mjs';
import { loadCompute, createComputeWorklet } from './compute.mjs';

function read(name) {
  return fs.readFileSync(new URL('./' + name, import.meta.url));
}

function captureError(fn) {
  try {
    fn();
  } catch (err) {
    return String(err?.message ?? err);
  }
  throw new Error('expected function to throw');
}

// 1. Multiple missing runtime rows reported together with exact symbols
const multiErr = captureError(() => instantiateFaber(read('missing_multi.wasm')));
assert.match(multiErr, /2 unresolved/);
assert.match(multiErr, /host does not implement runtime row: faber_rt_v1::__faber_rt_v1_no_such_a/);
assert.match(multiErr, /host does not implement runtime row: faber_rt_v1::__faber_rt_v1_no_such_b/);

// 2. Valid closed seam with missing options.seams provider names the exact option path
const seamErr = captureError(() => instantiateFaber(read('missing_seam.wasm')));
assert.match(seamErr, /missing seam provider for tela::audio\.play/);
assert.match(seamErr, /options\.seams\.audio\.play/);

// 3. Disallowed seam is explicitly diagnosed as disallowed (not generic missing import)
const disallowedErr = captureError(() => instantiateFaber(read('disallowed_seam.wasm')));
assert.match(disallowedErr, /disallowed browser seam tela::dom\.eval/);

// 4. Unknown import namespace
const unknownModErr = captureError(() => instantiateFaber(read('unknown_module.wasm')));
assert.match(unknownModErr, /unsupported import module: env::mystery/);

// 5. Non-function import
const nonFuncErr = captureError(() => instantiateFaber(read('non_func.wasm')));
assert.match(nonFuncErr, /unsupported non-function import \(global\): env::bad_global/);

// 6. Corrupt wasm bytes report compilation phase
const corruptErr = captureError(() => instantiateFaber(new Uint8Array([0, 1, 2, 3])));
assert.match(corruptErr, /instantiateFaber wasm compilation failed/);

// 7. Worklet surfaces diagnosable errors via port.postMessage({ type: 'error', message })
const registered = new Map();
globalThis.AudioWorkletProcessor = class {
  constructor() {
    this.messages = [];
    this.port = { postMessage: (msg) => this.messages.push(msg) };
  }
};
globalThis.registerProcessor = (name, cls) => registered.set(name, cls);
await import('./worklet.mjs');
const Processor = registered.get('faber-compute');

const badWorklet = new Processor({
  processorOptions: { module: new WebAssembly.Module(read('missing_multi.wasm')) },
});
assert.equal(badWorklet.messages.length, 1);
assert.equal(badWorklet.messages[0].type, 'error');
assert.match(badWorklet.messages[0].message, /faber_rt_v1::__faber_rt_v1_no_such_a/);
assert.match(badWorklet.messages[0].message, /faber_rt_v1::__faber_rt_v1_no_such_b/);

const missingModWorklet = new Processor({ processorOptions: {} });
assert.equal(missingModWorklet.messages.length, 1);
assert.equal(missingModWorklet.messages[0].type, 'error');
assert.match(missingModWorklet.messages[0].message, /Wasm worklet requires processorOptions\.module/);

// The actual browser import rows accept both collection kinds and retain their order.
const qstack = instantiateFaber(read('qstack.wasm')).exports;
const bits = (value) => { const view = new DataView(new ArrayBuffer(8)); view.setFloat64(0, value, true); return view.getBigInt64(0, true); };
for (const isStack of [0, 1]) {
  const h = qstack.new(isStack, 2, -1);
  qstack.push(h, bits(1.5));
  qstack.push(h, bits(2.5));
  assert.equal(qstack.get(h, 0n), isStack ? 2.5 : 1.5);
  assert.equal(qstack.get(h, 1n), isStack ? 1.5 : 2.5);
  const texts = qstack.new(isStack, 0, -1);
  qstack.push(texts, BigInt(qstack.text(12n)));
  qstack.push(texts, BigInt(qstack.text(34n)));
  assert.equal(qstack.text_eq(qstack.join(texts, qstack.text(0n)), qstack.text(12034n)), 1);
}

// 8. Runtime bounds and alignment diagnostics
const bounds = instantiateFaber(read('bounds.wasm'));
const misalignErr = captureError(() => bounds.exports.test_slice_write(4));
assert.match(misalignErr, /f64_slice_write misaligned offset: 4/);

const oobWriteErr = captureError(() => bounds.exports.test_slice_write(65536));
assert.match(oobWriteErr, /f64_slice_write out of bounds: offset 65536 \+ 8 bytes exceeds memory size 65536/);

const oobGetErr = captureError(() => bounds.exports.test_oob_get(5n));
assert.match(oobGetErr, /array index out of bounds: 5 \(length 1\)/);

const textOobErr = captureError(() => bounds.exports.test_text_oob(65532, 8));
assert.match(textOobErr, /text_from_mem out of bounds: offset 65532 \+ 8 bytes exceeds memory size 65536/);

const wrongKindErr = captureError(() => bounds.exports.test_wrong_handle_kind());
assert.match(wrongKindErr, /faber host handle \d+ has kind 'option', expected 'array'/);

// 9. Prototype property names on faber_rt_v1 are rejected as missing runtime rows
const protoErr = captureError(() => instantiateFaber(read('proto_imports.wasm')));
assert.match(protoErr, /2 unresolved/);
assert.match(protoErr, /host does not implement runtime row: faber_rt_v1::toString/);
assert.match(protoErr, /host does not implement runtime row: faber_rt_v1::__proto__/);

// 10. Page loader fetch/body/compile errors name the wasm module, preserve stage & cause, and processorerror preserves event.message
const origCompile = WebAssembly.compile;
let compileCalls = 0;
WebAssembly.compile = (...args) => {
  compileCalls += 1;
  return origCompile.apply(WebAssembly, args);
};
try {
  let addModuleCalls = 0;
  const fakeContext = {
    audioWorklet: {
      addModule: async () => {
        addModuleCalls += 1;
      },
    },
  };

  globalThis.fetch = async () => ({ ok: false, status: 404, arrayBuffer: async () => new ArrayBuffer(0) });
  await assert.rejects(
    () => loadCompute('probe.wasm'),
    /Wasm fetch failed for 'probe\.wasm': 404/,
  );
  await assert.rejects(
    () => createComputeWorklet(fakeContext, 'probe.wasm'),
    /Wasm fetch failed for 'probe\.wasm': 404/,
  );
  assert.equal(compileCalls, 0);
  assert.equal(addModuleCalls, 0);

  const fetchCause = new TypeError('Failed to fetch');
  globalThis.fetch = async () => {
    throw fetchCause;
  };
  for (const run of [() => loadCompute('probe.wasm'), () => createComputeWorklet(fakeContext, 'probe.wasm')]) {
    await assert.rejects(run, (err) => {
      assert.match(err.message, /Wasm fetch failed for 'probe\.wasm': Failed to fetch/);
      assert.doesNotMatch(err.message, /compilation/i);
      assert.equal(err.cause, fetchCause);
      return true;
    });
  }
  assert.equal(compileCalls, 0);
  assert.equal(addModuleCalls, 0);

  const bodyCause = new TypeError('Body stream read failed');
  globalThis.fetch = async () => ({
    ok: true,
    status: 200,
    arrayBuffer: async () => {
      throw bodyCause;
    },
  });
  for (const run of [() => loadCompute('probe.wasm'), () => createComputeWorklet(fakeContext, 'probe.wasm')]) {
    await assert.rejects(run, (err) => {
      assert.match(err.message, /Wasm fetch body read failed for 'probe\.wasm': Body stream read failed/);
      assert.doesNotMatch(err.message, /compilation/i);
      assert.equal(err.cause, bodyCause);
      return true;
    });
  }
  assert.equal(compileCalls, 0);
  assert.equal(addModuleCalls, 0);

  globalThis.fetch = async () => ({
    ok: true,
    status: 200,
    arrayBuffer: async () => new Uint8Array([0, 1, 2, 3]).buffer,
  });
  await assert.rejects(
    () => loadCompute('probe.wasm'),
    (err) => {
      assert.match(err.message, /Wasm compilation failed for 'probe\.wasm':/);
      assert.ok(err.cause instanceof WebAssembly.CompileError);
      return true;
    },
  );
  assert.equal(compileCalls, 1);
  assert.equal(addModuleCalls, 0);
} finally {
  WebAssembly.compile = origCompile;
}

const validWasm = read('bounds.wasm');
globalThis.fetch = async () => ({
  ok: true,
  status: 200,
  arrayBuffer: async () => validWasm.buffer.slice(validWasm.byteOffset, validWasm.byteOffset + validWasm.byteLength),
});
globalThis.AudioWorkletNode = class {
  constructor() {
    this.port = {};
    this._listeners = new Map();
  }
  addEventListener(type, fn) {
    this._listeners.set(type, fn);
    if (type === 'processorerror') {
      queueMicrotask(() => fn({ message: 'audio thread trap' }));
    }
  }
};
await assert.rejects(
  () => createComputeWorklet({ audioWorklet: { addModule: async () => {} } }, 'probe.wasm'),
  /Wasm worklet processor failed: audio thread trap/,
);
"#;
    let runner_path = dir.path().join("diag.mjs");
    fs::write(&runner_path, runner).unwrap();

    let output = Command::new("node")
        .arg(&runner_path)
        .current_dir(dir.path())
        .output()
        .expect("run node");
    assert!(
        output.status.success(),
        "diagnosability suite failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}
