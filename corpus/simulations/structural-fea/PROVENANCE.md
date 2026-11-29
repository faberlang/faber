# Structural FEA provenance

The Faber and Python implementations are original code for this solver. No
vendor solver source or reference output is embedded in the Faber solver.

- [MFEM Example 2](https://mfem.org/examples/#example-2-linear-elasticity)
  documents small-strain isotropic elasticity and a loaded cantilever:
  sigma = lambda tr(epsilon) I + 2 mu epsilon.
- [FEniCS numerical tour: 2D linear elasticity](https://comet-fenics.readthedocs.io/en/latest/demo/elasticity/2D_elasticity.py.html)
  documents strain, constitutive constants, virtual work, and comparison with
  beam theory. Its particular self-weight load is not this solver's end load.
- The Hex8 shape functions are N_a=(1+s_ax*xi)(1+s_ay*eta)(1+s_az*zeta)/8.
  Both implementations use full tensor-product two-point Gauss quadrature.
  Faber integrates the componentwise isotropic stiffness identity; the
  independent reference forms B and D, transforms through a geometry
  Jacobian, assembles B ⊺DB, and solves the reduced global matrix directly.
  Stress recovery evaluates the same eight natural sample locations, ordered
  xi outermost and zeta innermost with negative signs first. The reference
  independently constructs B at each point and computes D*B*u; it does not
  copy the Faber componentwise stress formula.
- The affine patch is a manufactured exact solution declared in
  `docs/archived/structural-fea/delivery.md`. Constant strain has zero body
  force in a homogeneous material. Exact exterior displacement determines
  the interior. It is a numerical verification control, not experimental data.
- The non-affine local control prescribes u=(x*y,0,0) on a 2×3×4 cell with
  E=1000 and nu=.25. Its exact stress in xx, yy, zz, xy, yz, xz order is
  ((lambda+2mu)*y, lambda*y, lambda*y, mu*x, 0, 0). Variation among the
  eight samples distinguishes integration-point recovery from repeated center
  stress. Like the affine patch, it is manufactured verification data.
- The slender cantilever control uses Euler–Bernoulli tip displacement
  F_z L³/(3 E I), I=ly*lz³/12. This is a limiting beam model, not the exact
  3D elasticity solution for a finite rectangular solid with a fully fixed
  end. Shear deformation, the clamp, and first-order-element locking account
  for differences; the dense 3D reference is the discrete-solve comparator.

Geometry, units, loads and discretization are recorded with every run. The
present output reports center stresses and eight Gauss stresses per cell.
The sampled Gauss maximum is distinct from the center maximum and is not a
converged surface peak or a maximum failure stress. VTK and figure colors use
maxima computed only from emitted Faber samples.
No physical-test validation or material-removal safety claim is made.
