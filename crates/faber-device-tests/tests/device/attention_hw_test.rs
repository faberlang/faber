//! Source attention output on Metal; the CPU KIR oracle is checked in radix-module.
use super::carried_reduce_hw_test::with_kernels;
use super::lane_copy_hw_test::run_on_metal;
use super::*;
use radix::program::mir::DeviceSelection;
use std::path::Path;

#[test]
fn attention_hw_matches_causal_gqa() {
    let package =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/attention-source");
    let Some((lines, stats)) = run_on_metal(&package, &[]) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    let values: Vec<f64> = lines
        .iter()
        .map(|line| line.trim().parse().expect("float output"))
        .collect();
    assert_eq!(values.len(), 128);
    for row in 0..4 {
        for head in 0..4 {
            for d in 0..8 {
                let expected = ((head / 2) * 16 + row + d) as f64;
                let got = values[row * 32 + head * 8 + d];
                assert!(
                    got.is_finite() && (got - expected).abs() < 1e-4,
                    "{row} {head} {d}: {got} != {expected}"
                );
            }
        }
    }
    assert!(stats.gpu_launch_count >= 1, "{stats:?}");
    with_kernels(&package, DeviceSelection::Metal, |dispatcher, kernels| {
        let kernel = kernels
            .iter()
            .find(|(_, name)| name == "attend")
            .expect("attention kernel")
            .0;
        let tensor = |shape: Vec<i64>, len| {
            Value::Tensor(Rc::new(RefCell::new(
                TensorValue::try_contiguous_typed(DenseStorage::F32(vec![0.0; len]), shape)
                    .expect("tensor"),
            )))
        };
        let mut args = [
            tensor(vec![2, 2, 4, 8], 128),
            tensor(vec![2, 4, 8], 64),
            tensor(vec![2, 4, 8], 64),
        ];
        dispatcher
            .borrow_mut()
            .dispatch(kernel, &mut args, Span::default())
            .expect("attention dispatch");
        let receipt = dispatcher.borrow().receipt();
        assert!(
            receipt
                .kir_launches
                .iter()
                .any(|(entry, _, _, count)| entry.contains("attend") && *count >= 1),
            "{:?}",
            receipt.kir_launches
        );
    })
    .expect("Metal remained available");
}

#[test]
fn cached_attention_matches_the_cpu_oracle_on_metal() {
    let package =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/attention-cached");
    let Some((lines, stats)) = run_on_metal(&package, &[]) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    let values: Vec<f64> = lines
        .iter()
        .map(|line| line.trim().parse().unwrap())
        .collect();
    assert_eq!(values.len(), 2);
    for (got, expected) in values.iter().zip([1.0, 2.0]) {
        assert!((got - expected).abs() < 1e-5, "{got} != {expected}");
    }
    assert!(stats.gpu_launch_count >= 1, "{stats:?}");
}
