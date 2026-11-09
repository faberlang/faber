# Provenance and review

Reviewed 2026-10-30 for publication. `faber.toml` and `src/` are the original
project-authored Faber package, moved from `corpus/acceptance/h264-encoder/`; there is
no duplicate shipping copy under `corpus/acceptance/`. The implementation was written
for this repository and does not include copied third-party encoder code.
Source comments and the private engineering notes cite the ITU-T H.264
recommendation for syntax/equations, but do not reproduce its text. The package
contains no dependency on the private acceptance benchmark tools at runtime.

2026-11-05 (simulation campaign): `src/clipgen.fab`, `src/intra.fab`,
`src/serial.fab`, the rewritten `smoke/`, and everything under `reference/`
are project-authored for the campaign, porting only this package's own
algorithm and the acceptance fixture producer's arithmetic (`translation`,
seed 20261030). `reference/h264_reference.py` and `reference/h264_numba.py`
are line-by-line Python ports of the same encode process — the CAVLC tables
are the normative Table 9-5/9-10/9-11/9-12 values already transcribed in
`src/cavlc.fab` — with no decoder or third-party encoder code. The bench
harness prints its measurements; no run outcomes, timing tables or expected
material are committed beyond the checked artifacts above.

`fixtures/translation-16x16-2.yuv` is a deterministic synthetic test clip
created by the repository's `corpus/acceptance/h264-encoder/common.py` fixture
producer (`translation`, 16×16, two frames, seed 20261030). It is not captured
or derived from third-party footage. SHA-256:

- input fixture, 768 bytes: `75bfb868444b57a213f0c3045e631c92257b5b0836680f4047ad304f62a041f0`
- expected Annex-B stream, 216 bytes: `4118b4caa57312909ebe813bb271d2356bcc1f77a96d17989efbd41e724bda46`
- expected reconstruction, 768 bytes: `ea59abf9ac5b8f1da347a42dc3d7b5c31eed62901449db5059a96e6cf1678e51`

2026-11-08 (simulation completion campaign): the chroma residual moved from
DC-only to full DC-plus-AC (constrained-baseline chroma 4×4 blocks, CAVLC
maxNumCoeff 15, CBP 47), which re-pinned the expected stream and
reconstruction above. The new artifacts were emitted by the Faber encoder
from this source at QP 28 with four workers; workers 1/2/4/8/18 produce
byte-identical output. FFmpeg independently decoded the new stream and its
decoded pixels matched the checked reconstruction exactly; the pure-Python
and Numba ports of the same process in `reference/` produce the same bytes at
both the fixture and the 256×128×12 measurement clip. The prior DC-only
artifacts (`6d6f0369…` stream, `aa3d7971…` reconstruction) remain recorded in
the campaign history and the 2026-10-30 receipts.

The expected stream and reconstruction were emitted by the Faber encoder from
this source at QP 28 with four workers. FFmpeg independently decoded the stream;
the stream metadata, I/P picture sequence, 30-fps SPS timing, decoded pixel
count, and exact decoded-to-reconstruction comparison passed. The hash-bound
receipt is retained in `corpus/acceptance/h264-encoder/results/public-fixture-2026-10-30.json`.
Benchmark harnesses, large comparison inputs and raw receipts stay under
`corpus/acceptance/h264-encoder/` and are not published in this directory.
