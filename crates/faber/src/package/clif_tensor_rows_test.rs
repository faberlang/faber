//! Tensor row-operation results the corpus reference cases pin in their expected
//! stdout. Each test computes the value through the production host bridge and
//! checks it against the reference expectation, so the bridge and the pinned
//! stdout cannot drift apart unnoticed.

use super::*;

#[test]
fn reference_activations_cross_entropy_loss_matches_the_expected_stdout() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live arena to this entry.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("tensor-rows-reference"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let register = |values: Vec<f64>, shape| {
            with_bridge(arena, |state| {
                let values = values.into_iter().map(Value::Float).collect();
                let Value::Tensor(tensor) =
                    tensor_value_kind(values, Some(DenseKind::F32), shape, Span::default())
                        .expect("tensor")
                else {
                    panic!("tensor carrier");
                };
                tensor_handle(state, &tensor)
            })
        };
        // The reference activations case's cross-entropy row: a rank-1 vector is one
        // batch, so the loss is the plain forward value over the four logits.
        let logits = register(vec![1.0, 2.0, 3.0, 4.0], vec![4]);
        let targets = register(vec![0.0, 0.0, 1.0, 0.0], vec![4]);
        // SAFETY: registered equal-shaped targets and logits and live arena.
        let loss = unsafe { tensor_rows::tensor_rows(arena, logits, 4, -1, 0.0, targets, 0) };
        let loss = f64::from_bits(loss as u64);
        // The ruled epsilon-free log-softmax forward: the maximum is subtracted and
        // one maximal term removed before `ln_1p`, in the bridge's fold order, so
        // the plan epsilon the recipe still carries is provably not applied.
        let ruled = 1.0 + ((-3.0_f64).exp() + (-2.0_f64).exp() + (-1.0_f64).exp()).ln_1p();
        assert_eq!(loss, ruled);
        // The case prints this loss under the f32 display contract, so its expected
        // stdout must carry the same digits the bridge produces.
        let printed = radix_runtime_contract::display::display_fractus(loss as f32);
        let case = include_str!("../../../../corpus/reference/method/tensor/activations.fab");
        let stdout = case
            .split("+++ text stdout")
            .nth(1)
            .and_then(|tail| tail.split("+++").next())
            .expect("stdout section");
        let expected = stdout
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .last()
            .expect("cross-entropy stdout line");
        assert_eq!(expected, printed);
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    // SAFETY: entry obeys the C ABI and does not retain its arena.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}
