# Provenance

This package implements the model contract in
`SCIENTIFIC_MODEL.md`. It uses the specified Gray–Scott
rates, explicit Euler reaction followed by explicit five-point Euler diffusion,
periodic boundaries, deterministic seed rectangles, and `f32` checked kernels.

The output fields are initialized on the host. Each time step launches the
public lane `react` kernel from the current state into a separate reaction-stage
pair, materializes the eight periodic neighbor views, then launches the public
lane `diffuse` kernel into the next state pair. The two state pairs alternate
between steps. Neither kernel reads a buffer it writes. Generic kernel
dimensions match the selected grid.

Materializing four shifted tensors per species adds eight full-field
intermediates to each step. This implementation makes no claim about device
residency or transfer elimination; route-specific transfer behavior remains
subject to measurement.

The independent implementation and numerical controls are maintained alongside
the acceptance materials. No device result is used to define the reference.
This package has no randomness, clipping, fallback solver, or relaxed kernel
tier.
