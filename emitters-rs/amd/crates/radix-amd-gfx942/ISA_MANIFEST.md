# gfx942 encoding references

The manual reference is AMD's [*AMD Instinct MI300 Instruction Set
Architecture: Reference Guide*](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-mi300-cdna3-instruction-set-architecture.pdf),
553 numbered pages, with the 5-August-2025 specification agreement. No
revision number is printed in the retrieved guide; the edition is pinned
by the Jina Reader rendering (561 PDF pages, published 27 March
2026). SHA-256 of that rendering, including its source metadata, is
`56b6e061c8307763180447100f5bd01e1ebd85614660cdcf4b8bd6f31ee600cf`
(not a hash of the PDF). AMD's specification agreement permits reference use
for designing products interfacing with AMD products and feedback; it retains
other rights and restricts copying and distribution. Consult the agreement
before use.

The machine-readable reference is AMD's `amdgpu_isa_cdna3.xml`, from
<https://gpuopen.com/download/machine-readable-isa/latest/>. Its document
metadata says release 2026-02-20, schema 1.1.1, AMD Public Use, MIT license,
copyright 2026 Advanced Micro Devices, Inc. SHA-256 of the XML is
`af24feb95c9230a87f694c814b0035e7448a57f8503b059f0282dba1e5f20d9c`.
The XML is not used at build time or distributed with this crate.

The independent byte vectors in `encode_test.rs` were assembled using LLVM
23.1.6 `llvm-mc -triple=amdgcn -mcpu=gfx942 -show-encoding`:

| XML encoding | Manual format and opcode sections | Example | bytes |
| --- | --- | --- | --- |
| ENC_SOPP | §13.1.5, 12.5 | s_endpgm | 00 00 81 bf |
| ENC_SOP1 | §13.1.3, 12.3 | s_mov_b32 s0, s1 | 01 00 80 be |
| ENC_SOP2 | §13.1.1, 12.1 | s_add_u32 s2, s3, s4 | 03 04 02 80 |
| ENC_SMEM | §13.2.1, 12.6 | s_load_dword s0, s[2:3], 0 | 01 00 02 c0 00 00 00 00 |
| ENC_VOP1 | §13.3.2, 12.8 | v_mov_b32_e32 v2, v3 | 03 03 04 7e |
| ENC_VOP2 | §13.3.1, 12.7 | v_add_f32_e32 v2, v3, v4 | 03 09 04 02 |
| ENC_VOP3 | §13.3.4, 12.11 | v_add_f32_e64 v2, v3, v4 | 02 00 01 d1 03 09 02 00 |
| VOP3_SDST_ENC | §13.3.5, 12.11 | v_add_co_u32_e64 v2, s[4:5], v3, v4 | 02 04 19 d1 03 09 02 00 |
| ENC_FLAT_GLBL | §13.6.1–13.6.2, 12.15.3 | global_load_dword v0, v[2:3], off | 00 80 50 dc 02 00 7f 00 |

