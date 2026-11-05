# Provenance

This package implements the model contract in
`SCIENTIFIC_MODEL.md`. It uses the specified Gray–Scott
rates, explicit Euler reaction followed by explicit five-point Euler diffusion,
periodic boundaries, deterministic seed rectangles, and `f32` checked kernels.

The output fields are initialized on the host. Each time step launches the
public lane `react` kernel from the current state into a separate reaction-stage
pair, then launches the public lane `diffuse` kernel into the next state pair.
`diffuse` binds the four periodic neighbor views of each species
(`shift(...).edge<wrap>()`) before its lane loop and reads them at the lane's
own coordinate; no neighbor field is materialized by the host. The two state
pairs alternate between steps. Neither kernel reads a buffer it writes. Generic
kernel dimensions match the selected grid.

Earlier revisions materialized eight full-field neighbor tensors on the host
each step and passed them to `diffuse`. The view form computes the same
`up + down + left + right - 4 * center` sum in the same order, and its output
is byte-identical to the materialized form. This implementation makes no claim
about device residency or transfer elimination; route-specific transfer
behavior remains subject to measurement.

The independent implementation and numerical controls are maintained alongside
the acceptance materials. No device result is used to define the reference.
This package has no randomness, clipping, fallback solver, or relaxed kernel
tier.
