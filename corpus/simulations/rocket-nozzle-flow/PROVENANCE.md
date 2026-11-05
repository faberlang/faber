# Provenance and review

- The Faber package under `src/` is project-authored in this repository; no
  third-party program source is included. Its modules are described in the
  [README](README.md).
- `fixtures/p89.json` is a byte-identical copy (SHA-256
  `fbdf66ad5a3c567ddff1b7f9bf52a15ec19e75580b15a25de5b276fc98e86889`) of the
  checked p89 case input kept with the private verification drivers. Its
  nozzle contour and published stagnation conditions derive from NASA's
  public CDV converging-diverging nozzle axial tables (public-domain data,
  transcribed and unit-converted by this project; no NASA file is shipped).
  The ambient temperature, plume envelope, uniform-static initial-condition
  steady-start margins and time horizon are authored schema inputs, not NASA
  measurements. The copy exists so the public smoke does not depend on the
  unexported `corpus/acceptance/` tree; it must stay byte-identical to the checked
  case.
- `smoke/` is the suite-served route smoke (the `a2-flood` pattern). It runs
  the package's own loader, geometry builder and device solver through the
  manifest-declared template base (`[paths.templates] q1d = "../src"`), so no
  solver source is duplicated. The stdout section of `smoke/src/main.fab` is
  the real reference-route output of its slice — the p89 case at the
  authored `coarse` mesh level (64 axial cells), four accepted SSP-RK2
  steps, quantized to integers for route robustness. The reference and
  multicore CPU routes were verified to print the same bytes; the smoke
  makes no Metal-route equality claim.
- The public adaptive q1D device entry is implemented, and the canonical p89
  Metal run is in progress. The README records that status and the remaining
  refinement and multidimensional stages. No completed steady/horizon result,
  `result.v1`, converged multidimensional solution or GPU performance claim is
  made here. Verification drivers, oracles and receipts remain under
  `corpus/acceptance/rocket-nozzle-flow/` and are not part of the public export.
