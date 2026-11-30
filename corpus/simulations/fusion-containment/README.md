# Fusion containment: one source, CPU or GPU

This package uses a prescribed toroidal magnetic field and Boris integration to
compare the same particle workload across the multicore CPU device, Metal, and
CUDA (`sm_80+`). It is an illustrative numerical simulation, not a
plasma-equilibrium solver or a prediction of a fusion device. It is the
headline CPU/GPU clustering example: Faber runs the same particle-lane source
on the CPU worker device, Metal GPU, or CUDA GPU (`fac machina` device-resident
launch sequence, on-device reductions, and `laxus` tier with `--safe`
verification). This is one host's CPU or one GPU, not a multi-node/multi-GPU
claim. The Latin source files and the existing Latin README remain below;
`src/magna.fab` is the small same-source route example.

## Performance versus optimized Python (2026-11-04)

The kernel-cost fix and the head-to-head comparison below were measured on
one host (Apple M5 Max, 6 P-cores + 12 E-cores, macOS, AC power) with a
release build of this checkout; every run is a fresh process, competitors
were interleaved, and the full distribution is in the retained receipt
[`corpus/acceptance/fusion-containment/receipts/perf-2026-11-04/`](../../corpus/acceptance/fusion-containment/receipts/perf-2026-11-04/).
The comparison answers one question: for the identical `magna.fab` workload
(same field table, seeds, Boris rotation, wall rule, float32 arithmetic and
output classes), how does Faber's execution compare with what a Python
practitioner writes — vectorized NumPy, or Numba (`@njit`, float32,
`prange`, IEEE semantics, `error_model='numpy'`)?

**Kernel cost fix, output-identical.** `src/orbita.fab` computed each grid
cell index with a linear search of up to 31 compared iterations per call,
twice per particle-step, because kernels previously lacked the f32→i32
floor conversion. The conversion is now lowered on every route, and the
kernel uses it directly. Outputs are byte-identical on the 256-particle
fixture (matching `fixtures/magna-256.expected`) and on 4,096- and
1,048,576-particle runs; gains: **CPU device 1.80×**, **Metal 1.37×**
(51.3 ms → 37.5 ms GPU time at 1,048,576 particles), reference 1.18×.

**Head-to-head at 1,048,576 particles (≈394.9M particle-steps).** All
competitors produce identical wall-class counts; see the receipt for every
sample.

| Competitor | Kernel time (best) | Process wall (best) |
| --- | ---: | ---: |
| Faber `--device metal` | **0.036 s** (GPU busy; 0.18 s device execution incl. transfers) | **0.27 s** |
| Numba, 18 threads (full CPU) | 0.615 s | 1.98 s |
| Numba, 8 threads | 1.289 s | 3.36 s |
| Numba, 1 thread | 10.20 s | 20.9 s |
| NumPy vectorized | 26.3 s | 51.8 s |
| Faber `--device cpu`, 8 threads (4,096 particles) | 4.9–11.0 s | 5.0–11.0 s |

Kernel-to-kernel, the Metal route is **17× faster than full-pool Numba,
36× faster than 8-thread Numba, and 727× faster than vectorized NumPy**;
end-to-end (process wall) it is 7.4×–195× ahead of the Python routes.
The CPU device route is honestly slower than Numba at matched thread
counts (≈1,000× at 8 threads): it is an interpreted MIR execution used
for portability and verification, not the performance path; Metal is.
A GPU-Python route (for example MLX) would also use the GPU but cannot
express this algorithm's per-particle early exit without the same masked
stepping the NumPy vector path uses, which measured 727× slower than the
Faber Metal kernel here; no MLX comparison is claimed.

**Native-compilation CPU routes** (probed 2026-11-04, receipt
`receipts/perf-2026-11-04/native-cpu-routes/`): the Cranelift `clif`
target fail-closes on this package — kernels, device values and lane
reductions are named gaps — so CraneLift cannot run this workload. The
`llvm-host` route is blocked by an upstream defect (the `faber-host-llvm`
runtime archive does not compile at this tip: `?` in a non-`Result`
closure, rustc E0277), recorded as a named incomplete result. The
compiled-to-Rust target does run: `faber build --target rust` emits a
cargo project whose release build executes the same workload natively,
single-threaded — 0.29 s at 4,096 particles (summary identical to the
device routes) and 74.4 s at 1,048,576 (wall-class counts and energy max
identical to Metal; total steps diverge 0.105%). The numerical mismatch is
in the Rust route's `f32` square-root lowering, not an inherent route
characteristic; see the diagnosis below. That is ~7× slower than serial Numba
(188 ns vs 26 ns per particle-step; the generated code carries per-access
guards) but ~17× faster than the interpreted CPU device projected to the
same workload — a native CPU fallback between the two, not a Numba competitor
on this kernel-shaped loop.

**Rust-route precision diagnosis (identified defect; not fixed in this unit).**
Rebuilding the package with `target/debug/faber build --target rust
corpus/simulations/fusion-containment` emits the Boris loop in
`target/faber/src/main.rs`. In that output, the `f32` radius and
field-magnitude calculations contain `((... as f64).sqrt() as f32)` (for
example, `l_r` and `l_bmag` in the orbit loop). The source's `.sqrt()` calls
use the Rust emitter's `generate_scalar_math` `f32` arm, which explicitly
widens the input to `f64`, calls `sqrt`, then narrows to `f32`
(`crates/radix-hir-rust/src/expr/call/intrinsics.rs`). By contrast, the
reference's Numba Boris kernel applies `np.sqrt` to `float32` values and keeps
the result binary32. The ordinary Boris component updates in emitted Rust are
`f32` expressions in source order (for example,
`let l_nx: f32 = l_vx + (l_ay * l_tz - l_az * l_ty) * l_s;`); they do not show
widened intermediates or reordered operands. This identifies the binary64
square-root intermediate as the Rust/kernel precision mismatch, rather than a
missing f32 rounding store in the Boris updates or operand reordering. The
handoff's 0.105% total-step gap is therefore a codegen defect, not a route
characteristic; changing that lowering belongs to a later unit.

**Where the 7× goes, and the ceiling for proof-driven emission**
(receipt `receipts/perf-2026-11-04/rust-route-decomposition/`). The
runtime `Tensor` accessor costs 7.3 ns per element access, of which the
per-access mutex is ~5.5 ns and the checking layer ~1.8 ns; the hot loop
additionally spends 18 `exact` i128 round-trips and 3 defensive tensor
clones per particle-step on facts the compiler can prove (the table is
never written during the loop, its shape is literal, and its indices are
clamped into range). A hand-patch of the generated artifact that ONLY
hoists the table into a one-time flat copy with unchecked interpolation —
outputs byte-identical at 256/4,096/1,048,576 — runs the same workload in
**10.6 s (7.0× faster, Numba-serial parity)**. The compiler already owns
both halves of realizing this generally: the `exact_int_range` interval
prover (needs min/max-with-literal clamp facts) and the
`TensorLoopAccess` borrow-hoisting machinery (needs its admission
generalized to proven read-only tensors, including small pure callees).
Checks belong exactly where the compiler is unsure; none of this moves a
trap or changes a result.

Two numerical footnotes. Total steps differ from Faber by 131 of
394,946,100 (3×10⁻⁷ relative): Faber's default kernel tier contracts FMAs
and Numba does not, so a handful of wall-boundary decisions fall one step
earlier or later; wall classes, energies and all compared observables are
unaffected. At 1,048,576 particles exactly one seeded particle starts with
zero velocity (a CRT coincidence of the three seed congruences), making its
energy drift 0/0 = NaN; Faber's Metal max-reduction drops the NaN and
NumPy's `nanmax`-equivalent reports 5.8×10⁻⁶ vs Faber's 5.9×10⁻⁶ — same
order, FMA-level difference.

Reproduce with
`corpus/acceptance/fusion-containment/perf/run_headtohead.py` (Faber
release binary plus the pinned Numba environment: numba 0.61.2, numpy
2.2.6, llvmlite 0.44.0 under an ignored `target/` venv) and
`corpus/acceptance/fusion-containment/perf/baseline_orbit.py` (also
self-checks against the 256-particle fixture numbers). These are same-host
ratios under the measurement rules of `performance/README.md`; they are
not a general language-performance score.

## Reference baselines and harnesses (`reference/`)

The sim tree carries its own Python-family reference under
[`reference/`](reference/): `orbit_baseline.py` implements the same
simulation process as `src/{magna,orbita}.fab` twice — a vectorized NumPy
path (masked stepping over the alive population) and a Numba `@njit` path
(one lane per particle, `prange`, a `--single` serial mode,
`error_model='numpy'`) — in binary32 with the Faber kernel's operand order.
`compare_baseline.py` states and checks the agreement tolerance against any
Faber transcript (wall-class counts exact, per-sample steps within one,
totals within 10⁻⁶ relative, positions 5×10⁻⁴ absolute at equal steps,
energy drift 10⁻⁴ absolute; the documented FMA wall-boundary flips are
reported, never gated away). `bench_routes.py` times the same workload
across routes in fresh interleaved processes (warmup discarded, medians with
p10/p90, environment recorded) and refuses to write its output inside the
repository: run outcomes and timing tables are report material, never
commits. The baseline agrees with the fixture transcript at 256 particles
and with the Metal and rust routes at 1,048,576 inside that tolerance; the
retained 2026-11-04 receipts above remain the historical record.

## Published equilibrium field probe

[`src/campus_publicus.fab`](src/campus_publicus.fab) reads the vendored
SPARCPublic FreeGS GEQDSK through the native `aeqdsk` reader, builds the flux
derivatives on the host, and evaluates the magnetic field on CPU or Metal.
[`PUBLISHED_EQUILIBRIUM.md`](PUBLISHED_EQUILIBRIUM.md) records the source,
coordinate and sign conventions, interpolation method, predeclared parity
limits, and stored-axis discrepancy. Run
[`corpus/acceptance/fusion-containment/run_published_field.py`](../../corpus/acceptance/fusion-containment/run_published_field.py)
for hash-bound CPU/Metal probe receipts. These checks compare two
implementations of the same rounded-node field model; orbit accuracy and
ASCOT benchmark claims remain future work.

## Route example and fixture

The new [scientific alpha experiment](SCIENTIFIC_MODEL.md) connects native
reproducible volume sampling, 3.5 MeV alpha normalization, flux-derived magnetic
field interpolation and resolved wall-impact locations. Its entry is
`src/experimentum.fab`; the original controls below remain unchanged.

For example, these runs observe the same source IDs for approximately 2.07
microseconds at two field strengths:

```sh
target/debug/faber run corpus/simulations/fusion-containment/src/experimentum.fab --device metal -- 32 33 50000 10000 5000 0
target/debug/faber run corpus/simulations/fusion-containment/src/experimentum.fab --device metal -- 32 33 50000 1000 500 0
```

The six operands are particle count, grid size, normalized timestep in
millionths of the time unit, step count, field scale in millitesla and first
global particle ID. `--device cpu --threads 4` selects the same calculation on
CPU workers. These remain idealized, collisionless, axisymmetric experiments;
their model, units, verification and remaining scientific work are specified
in the linked model document.

From the repository root, the checked fixture is the argument list in
[`fixtures/magna-256.args`](fixtures/magna-256.args), with the retained reference
transcript in [`fixtures/magna-256.expected`](fixtures/magna-256.expected): 256
particles, one batch, starting at particle ID 0. All routes below run the same
Faber source and compare against that expected transcript plus the independent
binary64 oracle.

```sh
cargo build -p faber

target/debug/faber run --device cpu --threads 4 corpus/simulations/fusion-containment/src/magna.fab -- 256 1 0
target/debug/faber run --device metal corpus/simulations/fusion-containment/src/magna.fab -- 256 1 0
target/debug/faber run --device cuda corpus/simulations/fusion-containment/src/magna.fab -- 256 1 0
# Add `--features interpreter` to the cargo build for `--device interpreter`;
# pass `--safe` on GPU routes to force default-tier IEEE rounding.

python3 corpus/acceptance/fusion-containment/smoke_routes.py --require-metal \
  --output corpus/acceptance/fusion-containment/receipts/released-1.17.0-route-smoke-2026-10-30
python3 corpus/acceptance/fusion-containment/run_partitions.py \
  --output corpus/acceptance/fusion-containment/receipts/partition-audit-public-2026-10-30
```

`--device interpreter` is the plain sequential oracle route (requires building
with `--features interpreter`). The CPU, Metal, and CUDA (`sm_80+`) device
routes run from the in-repo `cargo build -p faber` build (use `--release` for
timed runs) or a matching `faber-edge` release binary. The older instruction
that device routes "need the released Faber binary" described the October
pre-reorg state, when the device seam was excluded from the open-source export;
it is history, not instruction, and the retained route receipt verifies that
historical installed 1.17.0 executable
only.

The single timing table below reports end-to-end process wall time, not kernel
time or a portable performance claim. The first three rows are the retained
2026-10-30 measurements made with the then-released 1.17.0 executable on the
256-particle fixture — historical evidence, kept as captured; the current
in-repo build serves all three routes. The partition-driver rows use the
in-tree debug executable and the
same `magna.fab` source with 1,024 particles: they all produced wall-bin counts
`[142, 387, 334, 13, 148]` and matched the sampled binary64 oracle. The
partition driver retained stdout, stderr, stats and a hash-bound receipt.

| Route | Threads / partitions | Input | Process wall time (s) | Retained evidence |
| --- | ---: | --- | ---: | --- |
| `--device interpreter` | sequential | 256 particles | 2.960 | [release smoke receipt](../../corpus/acceptance/fusion-containment/receipts/released-1.17.0-route-smoke-2026-10-30/receipt.json) |
| `--device cpu` | 4 threads | 256 particles | 1.218 | [release smoke receipt](../../corpus/acceptance/fusion-containment/receipts/released-1.17.0-route-smoke-2026-10-30/receipt.json) |
| `--device metal` | 1 device | 256 particles | 0.271 | [release smoke receipt](../../corpus/acceptance/fusion-containment/receipts/released-1.17.0-route-smoke-2026-10-30/receipt.json) |
| `run_partitions.py`, CPU p1 | 4 threads / 1 partition | 1,024 particles | 5.818 | [partition receipt](../../corpus/acceptance/fusion-containment/receipts/partition-audit-public-2026-10-30/receipt.json) |
| `run_partitions.py`, CPU p2 | 4 threads / 2 partitions | 1,024 particles | 5.760 | [partition receipt](../../corpus/acceptance/fusion-containment/receipts/partition-audit-public-2026-10-30/receipt.json) |
| `run_partitions.py`, CPU p4 | 4 threads / 4 partitions | 1,024 particles | 5.874 | [partition receipt](../../corpus/acceptance/fusion-containment/receipts/partition-audit-public-2026-10-30/receipt.json) |
| `run_partitions.py`, Metal control | 1 device / 1 partition | 1,024 particles | 0.211 | [partition receipt](../../corpus/acceptance/fusion-containment/receipts/partition-audit-public-2026-10-30/receipt.json) |

`run_partitions.py`'s measured runs and population checks passed, but its overall
readiness verdict remains **blocked**: the receipt does not establish physical
multi-GPU execution or the required per-buffer span placement/capacity. CPU
logical partitions are local CPU execution only. Do not interpret these rows as
a multi-host or multi-GPU clustering result. The headline demonstration is
that one Faber source runs on the CPU worker device or Metal GPU, with the same
population result—not that partitioning increases hardware count.

The primary package sources remain Latin. A converter-generated English-reader
rendering of the canonical-momentum diagnostic, converted from
[`src/canonical.fab`](src/canonical.fab), is available at
[`english/canonical.fab`](english/canonical.fab). It was generated with
`faber convert --from la --to en --stdout
corpus/simulations/fusion-containment/src/canonical.fab`.

The main package entry `src/main.fab` also converts with:
`faber convert --from la --to en --stdout
corpus/simulations/fusion-containment/src/main.fab`.
The converter now retains mutable parameter access markers from imported
signatures during analysis. This lets `varia` output arguments passed to
`orbita.integra` match the callee's mutability, as in `faber check` and
`faber run`, closing the former converter gap without changing Faber syntax.
The Latin files in `src/` remain the package's primary program.

## Quick route smoke

The smoke package runs the checked 256-particle fixture workload
(`fixtures/magna-256.args` = `256 1 0`) through the package's own solver
modules over a manifest template base — `magna.fab`'s launch graph with the
fixture operands in place of the CLI arguments — and pins the fixture
transcript as the `+++ text stdout` oracle inside `smoke/src/main.fab`. It is
the served `sim/fusion-containment` case of the full corpus suite and a cheap
check of the reference, CPU, and Metal routes; all three print the same
nine-line transcript byte-identically. Run these from the repository root:

```sh
target/debug/faber run --device interpreter corpus/simulations/fusion-containment/smoke
target/debug/faber run --device cpu --threads 4 corpus/simulations/fusion-containment/smoke
target/debug/faber run --device metal corpus/simulations/fusion-containment/smoke
```

---

# Orbitae particularum in campo magnetico

Experimentum primum: programma Latinum, duae unitates, unus nucleus per
particulam. Campus magneticus in tabula communi 33 × 33 positus est. Nucleus
campum apud locum particulae per interpolationem bilinearem legit. Motus per
rotationem Boris computatur; particula ad primum gradum extra murum sistit.

## Exempla et mensurae

Omnia sunt sine dimensionibus: q/m = 1, R₀ = 3, radius minor = 1,
Δt = 0.05. Utrumque exemplum habet 256 particulas et summum 1,000 gradus.
Initia determinata sunt; velocitates ad tempus dimidii gradus pertinent.
Initia omnia apud y = z = 0 sunt, non distributio isotropa.

- `uniform`: Bᵣ = Bφ = 0, Bz = 1; exemplum ad gyrationem probandam.
- `torus`: Bᵣ = −0.3 z/R, Bφ = 3/R, Bz = 0.3(R−3)/R.

Campus secundus praescriptus est. Non est aequilibrium ex aequatione
Grad–Shafranov computatum. Murus est (R−3)² + z² = 1. Collisiones, campus
electricus, energia 3.5 MeV et turbatio desunt. Experimentum machinam veram
non praedicit.

Referentia analytica separata: [`EQUILIBRIUM.md`](EQUILIBRIUM.md) describit
campum Grad–Shafranov exactum, probationes Python et mensuras reproducibiles.
[`BIRTH_POPULATION.md`](BIRTH_POPULATION.md) definit fontem idealizatum
reproducibilem, contractum seminum/ID, fixture et probationem qualitatum.
Haec referentia exempla `uniform` et `torus` non mutat.

## Usus

Ex radice repositorii:

```sh
cargo build -p faber
target/debug/faber check corpus/simulations/fusion-containment --device metal
target/debug/faber run corpus/simulations/fusion-containment --device metal
python3 corpus/acceptance/fusion-containment/run_spike.py --output /private/tmp/fusion-orbit-proof
```

Via `--device metal` GPU expresse postulat. Via `--device cpu --threads 4`
idem opus in CPU probat. Probatio Python bibliotheca ordinaria sola eget.
Directorium exitus novum esse debet. Optio `--build` compilatorem aedificat.

## Experimentum maius

```sh
target/debug/faber run corpus/simulations/fusion-containment/src/magna.fab --device metal -- 1048576 1 0
python3 corpus/acceptance/fusion-containment/run_scale.py --output /private/tmp/fusion-orbitae-magnae
```

Argumenta sunt particulae per gregem, numerus gregum, et primus numerus
particulae. `run_scale.py` primum GPU metitur, deinde saltem unum secundum
operis GPU colligit. Si probationes valent, triginta secunda addita colligit.
Unus grex continet 1,048,576 particulas; usque ad 32 greges in una vocatione.
Tempus GPU ex mensuris singulorum nucleorum sumitur, non ex tempore hospitis.

Semina in GPU fiunt. Post omnem periodum 17,809,936 numerorum, distantia
radialis initialis 0.001 additur, ne status initiales iterentur. Tempus
physicum cuiusque orbitae manet 1,000 gradus: hoc est experimentum plurium
particularum, non orbitarum longiorum.

Census totius gregis in GPU computatur. Octo orbitae per gregem cum referentia
Python conferuntur. Haec comparatio exempla probat, non omnes particulas
independenter. Exitus et mensurae cuiusque vocationis in directorio servato sunt.

## Eadem programma in CPU

```sh
target/debug/faber run corpus/simulations/fusion-containment/src/magna.fab --device cpu --threads 8 -- 1024 1 0
python3 corpus/acceptance/fusion-containment/run_scale.py --device cpu --threads 8 --particles 1024 --output /private/tmp/fusion-cpu
python3 corpus/acceptance/fusion-containment/run_cpu.py --workers 1 2 4 8 --particles 1024 --output /private/tmp/fusion-cpu-probatio
```

Codex Faber idem manet. `--device cpu` eligit CPU; `--threads` numerum
operariorum eligit. Ansae `filum` easdem particulas inter operarios dividunt.
Optio `--device interpreter` sequitur viam simplicem, non hanc viam concurrentem.

In CPU `run_scale.py` numerum fixum particularum et gregum probat, non tempus
GPU. Optiones `--particles`, `--batches` et `--offset` pertinent ad CPU;
via Metal adhuc tempora unius et triginta secundorum probat.
`run_cpu.py` comparat exitus et tempora apud numeros operariorum diversos.
Ratio temporis CPU ad tempus elapsum usum plurium nucleorum demonstrat.

## Auditio partitionum

Eadem particulae 1,024 et idem numerus operariorum CPU (4) probantur cum
partitionibus 1, 2 et 4; adest etiam experimentum Metal sine partitione et
probatio Metal duarum partitionum logicarum ut metadata `device.runtime.span`
reperiatur. Ex radice repositorii, post `cargo build -p faber`:

```sh
python3 corpus/acceptance/fusion-containment/run_partitions.py \\
  --output corpus/acceptance/fusion-containment/receipts/partition-audit-YYYY-MM-DD
```

Directorium novum continet stdout, stderr, mensuras cuiusque vocationis et
`receipt.json` cum hash, verificatum per `receipt.sha256`. Partitio logica CPU
est tantum substitutum locale pro grege CPU; non est probatio plurium
hospitum neque GPU physicaliter multiplicitatis. Census particularum et
ordines muri aequaliter exacti esse debent; summa graduum `f32` admittit
errorem absolutum 0.5 gradus. Omnis transcriptio etiam contra exempla
referentiae `binary64` verificatur. Defectus probationis partitionum vel
locorum memoriae exitum falsum producit, sed receptaculum mensurae servatur.

`partition_compare.py` et `test_partition_compare.py` probationes metadatorum
span et census continent. Candidati munerum ex magnitudine memoriae tantum
indicantur: plures tensores `[N]` eiusdem magnitudinis sunt, et schema
mensurarum hodiernum IDs bufferorum ad bindinges Faber non coniungit. Relatio
cum sententia de promptitudine segmentorum in `PARTITION_AUDIT.md` est.

Exitus CSV habet locum, velocitatem, gradum ultimum et errorem energiae.
Numerus muri: 0 intus, 1 extra/supra, 2 intra/supra, 3 intra/infra,
4 extra/infra. “Extra” et “intra” hic R ≽ 3 et R < 3 significant.
Locus scriptus est post transitum muri, non punctum exactum intersectionis.

Comparatio postulat eandem fractionem intra murum et easdem quattuor
fractiones ictuum, errore unius particulae permisso in singulis ordinibus.
Error relativus energiae debet esse ≼ 10⁻⁴. Distantia locorum ultimorum
refertur, sed non est lex comparationis orbitarum longarum.

## Convergentia temporis ad horizonem fixum

`run_convergence.py` est studium finitum et reproducibile: 256 particulae,
eadem tabula 33 × 33, `dt = 0.05, 0.025, 0.0125`, atque horizon toroidalis
`T = 50` exactus (1,000, 2,000, 4,000 gradus). Singulus gradus mittitur in
CPU octo operariis et in una machina Metal; nullus numerus particularum,
reticuli, campi vel distributionis iactus generalizatur. Exemplum campi
uniformis sine muro habet `T = 2` et solutionem continuam analyticam.

Velocitas initialis declarata est `v(0)` physica. Pro quolibet `dt`, nucleus
conversionem inversam dimidii anguli gyrationis Boris, non simplicem
`dt/2`-push, facit ut velocitatem interpositam `v(-dt/2)` obtineat. Situs
incipit apud `t=0`; situs redditus est ad `T`, velocitas autem interposita ad
`T-dt/2`. Probatio uniformis errores positionis et phaseos refert, atque
ante experimentum ordinem secundum cum rationibus inter 3 et 5 (per
reductionem dimidiae magnitudinis) definit.

Usus a radice repositorii; directorium exitus novum esse debet:

```sh
python3 corpus/acceptance/fusion-containment/run_convergence.py --output /private/tmp/fusion-convergence
```

`receipt.json` continet hashes fontium et cuiusque exitus, horizontes, errores
analyticos, census reliquorum et fractiones omnium quinque generum muri, ac
Differentias temporum evasionis ad `dt=0.0125`. Discrepantiae backend CPU/Metal
et discrepantiae utriusque cum referentia binaria64 separatam sectionem habent;
non sunt confundendae cum mutatione temporis. `receipt.sha256` signat
recipissum JSON. Exitus CSV singulorum processuum in directorio dati manent;
quisque sub 256 KiB est. Mensura huius mutationis et probatio veteris
imperii servantur in `receipts/convergence-study-2026-10-30/`, cum SHA-256.

Proprietas `dt=0.05` pro observabilibus toroidalibus non praesumitur:
fractiones reliquorum et quinque generum muri, necnon differentiae temporum
evasionis ad optimam resolutionem, referuntur. In mensura servata fractiones
muri eadem manent; maximum discrimen temporis inter communes evasiones est
unus gradus grossioris resolutionis (`0.05`). Ergo `dt=0.05` sufficit ad has
fractiones in hoc exemplo, sed non ad tempora evasionis subtiliora quam unus
gradus. Hoc iudicium observatis innititur, non limine ad exitum accommodato.

## Examen aequilibrii exati nativi

`src/aequilibrium.fab` est portus Latinus campi aequilibrii exati. Tabula
33 × 33 in hospite per f64 construitur (a = 1/32, b = 1/8, R0 = 3, F0 = 3,
iuxta `EQUILIBRIUM.md`) et semel ad f32 rotundatur; deinde omnes 1,089 nodi
per `nota` scribuntur, ut Python possit contra oraculum independentem
comparare. Nucleus integrationis et murus absorbens veteres (`orbita.fab`)
manent; solum tabula campi mutatur. Populatio 256 particularum eadem est
atque in exemplo veteri; initia sunt v(0) physica, quae nucleus, more operis
convergentiae, conversione inversa dimidii anguli Boris ad v(−dt/2) pervertit.
Tempus gradus 0.05, horizon 1,000 graduum (T = 50).

Haec populatio examen moderationis est, non distributio plasma scientifica:
experimentum machinam veram non praedicit. Aequilibrium non solvitur (campus
datus ex familia exata est), physica muri non mutatur, neque exempla
`uniform`/`torus`, receptacula scalae aut opus scalae default tanguntur.

Usus a radice repositorii; directorium exitus novum esse debet:

```sh
python3 corpus/acceptance/fusion-containment/run_equilibrium.py --output /private/tmp/fusion-aequilibrium-proof
```

Directorium novum retinet imperia, identitates backend, hashes fontium et
binarii, stdout, stats et comparationes numericas utriusque backend (CPU octo
operariis et Metal). Omnes 1,089 nodi contra oraculum binary64 semel ad f32
rotundatum comparantur sub lege exposita: `nota` valorem f32 octo digitis
significantibus scribit, ergo unus ULP binary32 (dimidius ULP pro
decimalizatione impressa et dimidius ULP pro una rotatione hospitis)
admittitur; index Python `[z][r]` contra Faber `[r, z, component]` explicite
convertitur, et probationes comparationis tabulam transpositam et Br reversum
repellunt. Maxima pars admissa mensa: 0.47 ULP.

Omnis 256 ordines orbitarum per backend examinantur: status finitus,
consistentia terminationis et muri, energia (limites 10⁻⁴) et discrepantia a
referentia binary64, scilicet differentiae classium muri ≼ 2, differentia
gradus evasionis ≼ 1, locus ultimus — si graduatione evasionis differunt, ad
tempus commune (prior gradus, reflexo transitu ulterioris cum velocitate
dimidii gradus reddita) — tolerantia 5 × 10⁻⁴ comparatur. `receipt.sha256`
recipissum JSON signat. Mensura huius mutationis servatur in
`receipts/equilibrium-control-2026-10-30/`, cum SHA-256. Probationes
comparationis (`test_equilibrium_compare.py`) sine compilatore currunt.

## Fides et fines

Referentia separatim scripta est in Python, numeris binary64; nucleus utitur
`f32`, tabula in hospite per `f64` constructa et semel rotundata. Probationes
referentiae gyrationem discretam analyticam, motum parallelum, interpolationem
et conservationem energiae examinant.

Forma rotationis et tempora dimidii gradus sequuntur aequationes (3)–(4):
[Zafar et Khan, *Energy behavior of Boris algorithm*, 2021](https://doi.org/10.1088/1674-1056/abd161).
Hic campus electricus nullus est; conservatio energiae hic tantum affirmatur.

`GAPS.md` describit impedimenta instrumentorum. `receipts/` servat mensuras
locales. Hoc experimentum neque verificatorem omnium linguarum neque
solutorem aequilibrii neque probationem CUDA complet. In porta cotidiana
nondum inclusum est.
