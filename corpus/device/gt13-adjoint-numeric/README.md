# Numeric backward checks on Metal

This package exercises the generated reverse-mode companion on non-square
`[2, 3] ⋅ [3, 2]` inputs with signed values. The program recomputes the loss,
every element of the `x`, `w`, bias, and target adjoints, and a separate
bias-axis reduction in an independent f64 reverse pass on the host, and prints
how many kernel values fall outside the tolerance (`abs(got - want) <= 1e-6 +
1e-5 * abs(want)`). The expected stdout is that verdict, six lines of `0`.

The faber device test compares each output group on physical Metal against the
package's sequential reference route and also checks the generated adjoints
against an independent f64 reverse pass. Device comparisons use the neighboring
kernel tolerance `|got - reference| <= 1e-6 + 1e-6 * |reference|`; the test
skips cleanly when no Metal device is admitted.

Run the package with `faber run --device cpu corpus/acceptance/gt13-adjoint-numeric`
(or `--device metal`). The focused hardware evidence is
`cargo test -p faber --lib gt13_adjoint_numeric_hw_test` on macOS.
