use super::metal_text_kir_library;
use crate::package::config_with_locale;
use crate::package::mir::with_check_lowered_package_mir;
use radix::module::codegen::Target;
use std::path::{Path, PathBuf};

const LAUNCH_CHAIN_SOURCE: &str = r#"+++ toml
locale = "en"

+++ faber
@ public
kernel pass_on(tensor<f32, [1]> source, mut tensor<f32, [1]> destination) → void {
    for from source at [i] thread lane let value {
        destination[[i]] ← value
    }
}

@ cli { name = "launch-chain" }
@ operand { type = int, binding = n }
main args args {
    let signed n ← args.n
    mut tensor<f32, [1]> a ← tensor<f32, [1]> {}
    mut tensor<f32, [1]> b ← tensor<f32, [1]> {}
    a[[0]] ← 42.0
    b[[0]] ← 42.0
    for exclusive n let step {
        if step % 2 ≡ 0 {
            pass_on(a, mut b)
        }
        else {
            pass_on(b, mut a)
        }
    }
    let signed left ← a[[0]] ↦ signed via floor
    let signed right ← b[[0]] ↦ signed via floor
    print "values §"(left * 1000 + right)
}
"#;

const QKV_GLYPH_SOURCE: &str = r#"+++ toml
locale = "en"

+++ faber
@ kernel
@ public
fn qkv(tensor<f32, [64, 64]> wq, tensor<f32, [32, 64]> wk, tensor<f32, [32, 64]> wv, tensor<f32, [64]> x, mut tensor<f32, [64]> q, mut tensor<f32, [32]> k, mut tensor<f32, [32]> v) → void {
    q ⇇ wq ⋅ x
    k ⇇ wk ⋅ x
    v ⇇ wv ⋅ x
}

main {
    let tensor<f32, [64, 64]> wq ← tf32[64, 64] {}
    let tensor<f32, [32, 64]> wk ← tf32[32, 64] {}
    let tensor<f32, [32, 64]> wv ← tf32[32, 64] {}
    let tensor<f32, [64]> x ← tf32[64] {}
    mut tensor<f32, [64]> q ← tf32[64] {}
    mut tensor<f32, [32]> k ← tf32[32] {}
    mut tensor<f32, [32]> v ← tf32[32] {}
    qkv(wq, wk, wv, x, mut q, mut k, mut v)
    print q[[0]]
}
"#;

const PREFILL_TRANSPOSE_NORM_SOURCE: &str = r#"+++ toml
locale = "en"

+++ faber
@ kernel
@ public
fn norm_rows<size T, size D>(tensor<f32, [T, D]> nrx, tensor<f32, [D]> nrw, mut tensor<f32, [T, D]> nro, f32 nreps) → void {
    nro ⇇ nrx.rms_norm(axis 1, nreps, nrw)
}

@ kernel
@ public
fn product_t<size T, size K, size N>(tensor<f32, [T, K]> ptx, tensor<f32, [N, K]> ptw, mut tensor<f32, [T, N]> pty) → void {
    let _ wt ← ptw.transpose()
    pty ⇇ ptx ⋅ wt
}

main {
    let size T ← 4
    let tensor<f32, [size T, 32]> x ← tf32[size T, 32] {}
    let tensor<f32, [32]> w ← tf32[32] {}
    let tensor<f32, [16, 32]> wt ← tf32[16, 32] {}
    mut tensor<f32, [size T, 32]> norm ← tf32[size T, 32] {}
    mut tensor<f32, [size T, 16]> out ← tf32[size T, 16] {}
    norm_rows(x, w, mut norm, 0.00001)
    product_t(norm, wt, mut out)
    print out[[0, 0]]
}
"#;

const GEMV_SPLIT_K_SOURCE: &str = r#"+++ toml
locale = "en"

+++ faber
@ public
kernel gemv_part<size N, size P, size K>(tensor<f32, [K]> gpx, tensor<f32, [N, K]> gpw, mut tensor<f32, [N, P]> gpo) → void {
    for from gpo at [i, p] thread lane let e {
        mut f32 acc ← 0.0
        mut i32 k ← p
        let i32 kn ← K
        for exclusive kn while k ≺ kn {
            acc ← acc + gpw[[i, k]] * gpx[[k]]
            k ← k + P
        }
        gpo[[i, p]] ← acc
    }
}

@ public
kernel gemv_fin<size N, size P>(tensor<f32, [N, P]> frp, mut tensor<f32, [N]> fro) → void {
    for from fro at [j] thread lane let e {
        mut f32 acc ← 0.0
        for exclusive P let q {
            acc ← acc + frp[[j, q]]
        }
        fro[[j]] ← acc
    }
}

main {
    let tensor<f32, [64]> x ← tf32[64] {}
    let tensor<f32, [32, 64]> w ← tf32[32, 64] {}
    mut tensor<f32, [32, 8]> part ← tf32[32, 8] {}
    mut tensor<f32, [32]> out ← tf32[32] {}
    gemv_part(x, w, mut part)
    gemv_fin(part, mut out)
    print out[[0]]
}
"#;

const ATTENTION_DECODE_SOURCE: &str = r#"+++ toml
locale = "en"

+++ faber
@ public
kernel scores_wide<size H, size C, size R, size KVD>(tensor<f32, [R]> awqkv, tensor<f32, [C, KVD]> awkc, mut tensor<f32, [H, C]> awsc, i32 awpos, i32 awdh, i32 awgroup, f32 awscale) → void {
    for from awsc at [h, c] thread lane let e {
        if c ≼ awpos and awgroup ≻ 0 and awdh ≽ 1 and awdh ≼ 64 {
            let i32 dh ← awdh
            let i32 base ← h / awgroup * dh
            mut f32 acc ← 0.0
            for exclusive dh let k {
                acc ← acc + awqkv[[h * dh + k]] * awkc[[c, base + k]]
            }
            awsc[[h, c]] ← acc * awscale
        }
    }
}

@ public
kernel softmax_wide<size H, size C>(tensor<f32, [H, C]> smsc, mut tensor<f32, [H]> smmx, mut tensor<f32, [H]> smsm, i32 smpos) → void {
    for from smmx at [h] thread lane let e {
        if smpos ≽ 0 and smpos ≺ C {
            let i32 n ← smpos + 1
            mut f32 m ← smsc[[h, 0]]
            for range 1 ‥ n let k {
                if smsc[[h, k]] ≻ m {
                    m ← smsc[[h, k]]
                }
            }
            smmx[[h]] ← m
            mut f32 acc ← 0.0
            for exclusive n let q {
                acc ← acc + (smsc[[h, q]] - m).exp()
            }
            smsm[[h]] ← acc
        }
    }
}

@ public
kernel attn_wide<size QD, size H, size C, size KVD>(tensor<f32, [H, C]> axsc, tensor<f32, [H]> axmx, tensor<f32, [H]> axsm, tensor<f32, [C, KVD]> axvc, mut tensor<f32, [QD]> axctx, i32 axpos, i32 axdh, i32 axgroup) → void {
    for from axctx at [j] thread lane let e {
        if axgroup ≻ 0 and axdh ≽ 1 and axpos ≽ 0 and axpos ≺ C {
            let i32 dh ← axdh
            let i32 h ← j / dh
            let i32 d ← j % dh
            let i32 base ← h / axgroup * dh
            let i32 n ← axpos + 1
            mut f32 acc ← 0.0
            for exclusive n let q {
                acc ← acc + (axsc[[h, q]] - axmx[[h]]).exp() ÷ axsm[[h]] * axvc[[q, base + d]]
            }
            axctx[[j]] ← acc
        }
    }
}

main {
    let size C ← 8
    let tensor<f32, [128]> qkv ← tf32[128] {}
    let tensor<f32, [size C, 32]> kc ← tf32[size C, 32] {}
    let tensor<f32, [size C, 32]> vc ← tf32[size C, 32] {}
    mut tensor<f32, [4, size C]> sc ← tf32[4, size C] {}
    mut tensor<f32, [4]> mx ← tf32[4] {}
    mut tensor<f32, [4]> sm ← tf32[4] {}
    mut tensor<f32, [64]> ctx ← tf32[64] {}
    scores_wide(qkv, kc, mut sc, 7, 16, 2, 0.25)
    softmax_wide(sc, mut mx, mut sm, 7)
    attn_wide(sc, mx, sm, vc, mut ctx, 7, 16, 2)
    print ctx[[0]]
}
"#;

// Every inference-shape fixture must lower to Metal KIR without a capability refusal.
#[test]
fn inference_metal_admission() {
    let _metal_emitter = faber_device_runtime::device_kernels_metal::replay::enter();
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let root = manifest_dir.join("../..");
    let temp = tempfile::tempdir().expect("create inference fixture temp dir");

    let mut entries: Vec<(&str, PathBuf)> = vec![
        (
            "runtime_rowops",
            manifest_dir.join("../faber/tests/fixtures/runtime_rowops.fab"),
        ),
        (
            "runtime_rowops_rank3",
            manifest_dir.join("../faber/tests/fixtures/runtime_rowops_rank3.fab"),
        ),
    ];
    for (name, source) in [
        ("launch-chain", LAUNCH_CHAIN_SOURCE),
        ("qkv-glyph", QKV_GLYPH_SOURCE),
        ("prefill-transpose-norm", PREFILL_TRANSPOSE_NORM_SOURCE),
        ("gemv-split-k", GEMV_SPLIT_K_SOURCE),
        ("attention-decode", ATTENTION_DECODE_SOURCE),
    ] {
        let path = temp.path().join(format!("{name}.fab"));
        std::fs::write(&path, source).expect("write inline inference fixture");
        entries.push((name, path));
    }
    for name in [
        "a1-rungs",
        "a1-bias-runtime",
        "a1-copy-into-runtime",
        "a1-matmul",
        "a1-matmul-return",
        "a1-matmul-runtime",
        "a1-matmul-runtime-batched",
        "a1-matmul-runtime-return",
        "c4-gemv-slab",
        "c4-grid-reduce",
        "c4-scan-device",
    ] {
        entries.push((
            name,
            root.join("corpus/device").join(name).join("src/main.fab"),
        ));
    }

    let mut failures = Vec::new();
    for (rung, entry) in entries {
        let (config, _) = match config_with_locale(Target::MirMetal, &entry, None, None) {
            Ok(config) => config,
            Err(diagnostic) => {
                failures.push(format!("{rung}: config failed: {diagnostic:?}"));
                continue;
            }
        };
        let library = with_check_lowered_package_mir(&config, &entry, |lowered| {
            metal_text_kir_library(lowered, &entry)
        });
        match library {
            Err(diagnostics) => failures.push(format!("{rung}: lowering failed: {diagnostics:?}")),
            Ok(Err(diagnostics)) => {
                failures.push(format!(
                    "{rung}: Metal requirement/library check failed: {diagnostics:?}"
                ));
            }
            Ok(Ok(library)) => {
                failures.extend(library.refused.into_iter().map(|(function, reason)| {
                    format!("{rung}: kernel {} refused: {reason}", function.0)
                }));
            }
        }
    }

    assert!(
        failures.is_empty(),
        "inference rungs have Metal KIR failures:\n{}",
        failures.join("\n")
    );
}
