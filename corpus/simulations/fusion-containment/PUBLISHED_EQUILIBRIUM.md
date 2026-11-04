# Published equilibrium field probe

This probe reads a published GEQDSK directly from Faber through the native
`aeqdsk` module. It builds the flux grid and derivatives on the host in f64,
rounds the grid data once to f32, then evaluates flux and magnetic field on CPU
or Metal. It is a standalone input and field-evaluation check. It does not
validate particle-orbit accuracy or heating.

## Input and conventions

The fixture is the `LmodeLowerSingleNull/VV/equilibrium.geqdsk` snapshot from
SPARCPublic commit
`5b913b8216d05346b22e2e1e87c2ff100761613f`. Its 291,934 bytes have SHA-256
`bf6aed3ff09488a96f566225a4e363c9237252f649ad8f370761e61eba4f846f`. It is a
FreeGS-generated public design snapshot. No experimental measurements or
validation labels are supplied. Publications or presentations using this
input should acknowledge the SPARC primary-reference and X-point-target data
provided by Commonwealth Fusion Systems, following the notice in the fixture
README. The fixture and its notices are under
[`fixtures/sparc-vv/`](fixtures/sparc-vv/).

The tabulated grid is 129 × 129, with R from 0.1 to 3.5 m and Z from −3 to 3 m.
The evaluator uses a right-handed R, φ, Z coordinate system, with φ increasing
counterclockwise when viewed from above. It interprets ψ as poloidal flux per
radian in Wb/rad and uses

```text
B_R   = -ψ_Z / R
B_Z   =  ψ_R / R
B_φ   =  F(ψ) / R
```

There is no implicit 2π factor or sign conversion. This interpretation is
supported by the named generator, coordinate orientation, and source signs;
the source does not certify a COCOS convention. Fpol, Bt, Ip, and q retain their
source signs. Fpol uses linear interpolation in normalized flux and continues
with its endpoint value outside the plasma-profile interval.

## Field method

The source psi array is R-fastest, indexed as `z * nr + r`. The native reader
retains that input. The field builder rearranges values into its own
`[R,Z]` host arrays, then computes ψ_R and ψ_Z with second-order finite
differences: centered stencils in the interior and one-sided stencils at each
edge. ψ_RZ is the tensor product of those same R and Z stencils.

The device table has shape `[NR,NZ,4]` and stores ψ, ψ_R, ψ_Z, ψ_RZ in that
order. Fpol is a separate `[NR]` tensor. Every host node value and grid scalar
is rounded once to f32 before the query kernel runs. Bicubic Hermite
interpolation uses the independent R and Z spacings. The poloidal components
come from the same interpolated flux surface. Spatial queries must be finite,
have R > 0, and lie inside the data rectangle; invalid queries fail on the host
before a kernel launch. Coordinates are printed from their stored f32 values so
the independent comparison receives the same inputs as the device.

## Queries and parity limits

Run the native program with the vendored input and its deterministic default
set:

```sh
target/debug/faber run corpus/simulations/fusion-containment/src/campus_publicus.fab \
  --device metal -- corpus/simulations/fusion-containment/fixtures/sparc-vv/equilibrium.geqdsk
```

The raw arguments are an input path followed by zero or more R,Z pairs. With no
pairs, the program evaluates 16 points: the header axis and 15 fixed pairs of
fractions of the R and Z spans. The R fractions are
`[0.083,0.917,0.211,0.789,0.333,0.667,0.125,0.875,0.271,0.729,0.417,0.583,0.047,0.953,0.501]`;
the Z fractions are
`[0.137,0.863,0.789,0.211,0.667,0.333,0.875,0.125,0.417,0.583,0.729,0.271,0.953,0.047,0.499]`.
There may be at most 64 explicit queries. Each output query row is
`query,index,r_f32,z_f32,psi,br,bphi,bz`; the metadata row includes NR, NZ,
rounded grid bounds and spacings, and rounded simag/sibry. The query values psi
are Wb/rad and Br, Bphi, Bz are tesla.

Before real-case runs, the native-to-reference limits were fixed at

- `|Δψ| ≤ 1e-4 Wb/rad`;
- `|ΔB| ≤ 5e-4 T + 5e-5 × |B_reference|` for each field component.

The Python reference is `GeqdskField(eq, round_nodes=True)`. Both sides use the
same f32-rounded grid, profile, scalar metadata, and stored f32 query
coordinates; the comparison tests implementation parity for this numerical
model. It is not an independent scientific-accuracy or convergence result.
The native driver checks the selected backend, measured CPU execution, exactly
one Metal launch with GPU busy time, full query population, output-size and
time bounds, and records start/end input, source, and binary hashes plus hashes
of the raw stdout, stderr, and stats files. Each run requires a new output
directory. The timestamped example below uses a fresh path:

```sh
out="corpus/acceptance/fusion-containment/receipts/published-field-2026-10-31/native-rerun-$(date +%Y%m%d-%H%M%S)"
python3 corpus/acceptance/fusion-containment/run_published_field.py \
  --output "$out"
```

Existing output directories are refused. The root receipt, root-level raw
artifacts, and axis, Ampere, and ASCOT diagnostics in
[`corpus/acceptance/fusion-containment/receipts/published-field-2026-10-31/`](../../corpus/acceptance/fusion-containment/receipts/published-field-2026-10-31/)
are immutable historical eq-3.2 records. `native-final/` is also historical.
The latest completed native field run before the axis metadata cross-check is
[`native-tidy/`](../../corpus/acceptance/fusion-containment/receipts/published-field-2026-10-31/native-tidy/).
Its receipt and raw artifacts describe the tidied source snapshot, including
the document version present at that run. The subsequent 16-point CPU/Metal
run in
[`native-metadata/`](../../corpus/acceptance/fusion-containment/receipts/published-field-2026-10-31/native-metadata/)
binds this revision of this document without changing the numerical method.
The separate two-point axis metadata cross-check is retained under
[`axis-crosscheck-2026-10-31/`](../../corpus/acceptance/fusion-containment/receipts/axis-crosscheck-2026-10-31/);
it does not replace the 16-point field run.

## Metadata interpretation and numerical observations

The GEQDSK fields labelled as magnetic-axis coordinates are
(1.85000869, 0.02032230478) m. That label is distinct from the companion
NetCDF's `R0`, whose description is “Geometric major radius,” from a stationary
point computed for a specified interpolant, and from a provider-certified
physical magnetic axis. Independent spline degrees and the project's Hermite
interpolant place their stationary points near R=1.87559–1.87560 m; the exact
coordinates depend on the interpolant. The distinction and cross-check
evidence are documented in
[`corpus/acceptance/fusion-containment/AXIS_METADATA.md`](../../corpus/acceptance/fusion-containment/AXIS_METADATA.md).

For this specific difference, the independent raw decoder, FreeQDSK and Faber
agree on the parsed numeric values, and CPU/Metal agree with the rounded-node
reference at the two diagnostic points. This excludes Faber parsing or device
execution as its cause in the recorded run. It does not prove the published
equilibrium is wrong, establish a scientific discovery, certify the physical
axis, or justify replacing source coordinates. The native reader keeps the
header and raw flux unchanged; no coordinate correction is made.

A coarse Ampere integration gave −8.49924 MA against the −8.5 MA header value.
This supports the sign and no-2π interpretation as an observation, not as an
application-accuracy gate. A separate eight-point ASCOT comparison used a
different interpolation method and differed by up to 1.95 mT; those
interpolation differences are distinct from the native-to-rounded-reference
parity limits above. Neither observation establishes an orbit benchmark by
itself. The orbit simulation and ASCOT comparison are evaluated separately;
this field parity record makes no heating claim.
