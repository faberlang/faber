# CUDA hardware differentials: last passing run

> Historical: the NVVM emitter and the CUDA differential harness were retired
> after this run. The verdicts record that retired lane.

Written by the retired CUDA differential harness (2026-10-07).

| Toolchain | |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5070 (compute capability 12.0, built for `sm_120`) |
| Driver | 610.57.04 |
| Compiler | clang version 22.1.8 |
| PTX flags | `-O2 -fno-slp-vectorize --cuda-feature=+ptx87 -march=sm_120` (the product's) |

**116 kernels** (one of every kind the retired NVVM emitter produced) built with the product's flags, and
with `-O1` as the reference. **11 physical tests passed, 0 failed:**

- the fake's PTX signature reader agrees with the driver: 116 entries;
- the descriptor's block geometry computes the same bits as the one-thread geometry for every generic kernel;
- the product-flags PTX computes the same bits as the `-O1` PTX: 100 bitwise identical, 16 with unchanged PTX;
- RMSNorm, layer norm (bitwise), causal softmax and fused attention match their CPU references (f64 for the last two);
- `exp` is within 3 ulp, division and `sqrt` are correctly rounded (ruling 26(c));
- a misaligned binding is refused on the real driver and the context survives.

This harness was retired with the NVVM emitter; the receipt is retained as
historical evidence of that lane.
