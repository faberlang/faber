# Training adjoint on Metal

This package is a small, self-contained linear-bias loss with a generated
reverse-mode companion. Its forward consists of matrix multiplication, bias
addition, and mean reduction. The companion returns gradients for `x`, `w`, and
`b` in parameter order.

The device-image proof checks that both the forward and generated backward
contain multiple ordered kernel units. The hardware test runs the package on
Metal through the normal package device route, then compares every printed
result with the sequential reference runner using
`|got - reference| <= 1e-6 + 1e-6 * |reference|`. It skips when no Metal
device is available.

Run the acceptance package directly with `faber run --device metal
corpus/acceptance/training-adjoint`. The focused hardware proof is
`cargo test -p faber --lib training_adjoint_hw_test` on macOS.
