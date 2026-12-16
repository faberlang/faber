# Metal hardware differentials: last passing run

Written by `scripta/device-differentials-metal` (2026-11-02); overwritten by each passing run.

| Toolchain | |
| --- | --- |
| Chip | Apple M5 Max |
| macOS | 27.0.1 (26A434) |
| Metal compiler | Apple metal version 32023.921 (metalfe-32023.921.6) |
| MSL compile options | `fast_math=off` (fast math off, F9 ruling 26(e)) |

**12 tests passed, 0 failed** (release build, `--include-ignored`, one thread) across
`metal_port_parity`, `metal_float_contract`, `metal_elementwise_geometry`,
`physical_enumeration_test` and `session_metal_test` in `crates/radix-device-metal/tests/`.

Re-run after any change of chip, macOS or the Metal compiler (nothing goes red automatically; run this script), and after any change to
emitted MSL or the MSL compile options: `scripta/device-differentials-metal`.
