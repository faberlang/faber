"""Independent f64 quasi-1D nozzle-flow baseline (the Python-family baseline).

This module ports the same simulation process the Faber package under
`../src/` performs, on the same fixture (`../fixtures/p89.json`) and the same
mesh levels: the strict case schema's normalization, the Hermite-contour
Gauss-quadrature geometry builder, and the SSP-RK2 + MUSCL(minmod) +
HLLE-Einfeldt finite-volume update with characteristic inlet/outlet states,
the face-area pressure source, CFL timesteps clipped to the diagnostic and
snapshot event clock, and the same accept/retry policy.

It exists for the performance campaign: Faber runs this process in f32
device tensors over f64-normalized geometry; this baseline keeps the whole
solve in f64 (NumPy-vectorized spatial operator, plus an equivalent whole-loop
Numba @njit variant). Agreement between the two is a stated-tolerance
question, never a bit-identity claim; see `bench_nozzle.py`.

Module layout mirrors the Faber sources it ports:

  build_geometry      <- q1d_geometry.fab (f64 host geometry, same order)
  reference_scales    <- q1d_case.fab reference_scales
  normalize_case      <- q1d_case.fab normalize_case (geometry kept f64 here)
  spatial_operator_np <- q1d_device_fields.fab spatial_operator
  advance_case_np     <- q1d_device_step.fab advance_case_batch
  advance_case_numba  <- the same controller as one compiled loop

The steady/convergence assessment (assess_convergence) is not ported: on p89
it never fires in the benchmarked windows (the residual ratio starts near 1
and the criterion needs 1e-4), so it is behavior-equivalent to omit for the
agreement and timing runs documented here.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

PI = 3.141592653589793238462643383279502884
GAUSS_OUTER_NODE = 0.8611363115940525752239464888928095
GAUSS_INNER_NODE = 0.3399810435848562648026657591032447
GAUSS_OUTER_WEIGHT = 0.3478548451374538573730639492219994
GAUSS_INNER_WEIGHT = 0.6521451548625461426269360507780006

# Faber f32 narrowing of cfl (0.3) differs from f64 0.3; the baseline uses the
# authored f64 value and states the difference in the tolerance report.


class CaseError(Exception):
    """The case input is unusable (loader strictness, ported)."""


def load_case(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def selected_cells(case: dict[str, Any]) -> int:
    for level in case["mesh"]["levels"]:
        if level["id"] == case["mesh"]["selected_level"]:
            return int(level["internal_axial_cells"])
    raise CaseError("selected_mesh_level_missing")


# ---------------------------------------------------------------------------
# Geometry (port of q1d_geometry.fab; f64, same accumulation order)
# ---------------------------------------------------------------------------


@dataclass
class Geometry:
    cells: int
    face_x: np.ndarray  # (F,) f64 meters
    face_area: np.ndarray  # (F,) f64 m^2
    cell_volume: np.ndarray  # (N,) f64 m^3
    cell_center: np.ndarray  # (N,) f64 meters


def _radius_on_segment(nodes, segment: int, x: float) -> float:
    x0 = nodes[segment]["x_m"]
    x1 = nodes[segment + 1]["x_m"]
    h = x1 - x0
    if h <= 0.0:
        raise CaseError("contour_x_not_strictly_increasing")
    r0 = nodes[segment]["radius_m"]
    r1 = nodes[segment + 1]["radius_m"]
    m0 = nodes[segment]["dr_dx"]
    m1 = nodes[segment + 1]["dr_dx"]
    t = (x - x0) / h
    t2 = t * t
    t3 = t2 * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2
    radius = h00 * r0 + h10 * h * m0 + h01 * r1 + h11 * h * m1
    if radius <= 0.0 or not math.isfinite(radius):
        raise CaseError("nonpositive_interpolated_radius")
    return radius


def _radius_at(nodes, x: float) -> float:
    segment_count = len(nodes) - 1
    for segment in range(segment_count):
        if x <= nodes[segment + 1]["x_m"]:
            return _radius_on_segment(nodes, segment, x)
    radius = nodes[-1]["radius_m"]
    if radius <= 0.0 or not math.isfinite(radius):
        raise CaseError("nonpositive_interpolated_radius")
    return radius


def _area_on_segment(nodes, segment: int, x: float) -> float:
    radius = _radius_on_segment(nodes, segment, x)
    area = PI * radius * radius
    if area <= 0.0 or not math.isfinite(area):
        raise CaseError("invalid_area_integrand")
    return area


def _integrate_segment(nodes, segment: int, cell_left: float, cell_right: float):
    x0 = nodes[segment]["x_m"]
    x1 = nodes[segment + 1]["x_m"]
    left = max(cell_left, x0)
    right = min(cell_right, x1)
    if right <= left:
        return 0.0, 0.0
    midpoint = (left + right) / 2.0
    half_width = (right - left) / 2.0
    x_outer_left = midpoint - half_width * GAUSS_OUTER_NODE
    x_inner_left = midpoint - half_width * GAUSS_INNER_NODE
    x_inner_right = midpoint + half_width * GAUSS_INNER_NODE
    x_outer_right = midpoint + half_width * GAUSS_OUTER_NODE
    area_outer_left = _area_on_segment(nodes, segment, x_outer_left)
    area_inner_left = _area_on_segment(nodes, segment, x_inner_left)
    area_inner_right = _area_on_segment(nodes, segment, x_inner_right)
    area_outer_right = _area_on_segment(nodes, segment, x_outer_right)
    volume = half_width * (
        GAUSS_OUTER_WEIGHT * (area_outer_left + area_outer_right)
        + GAUSS_INNER_WEIGHT * (area_inner_left + area_inner_right)
    )
    first_moment = half_width * (
        GAUSS_OUTER_WEIGHT
        * (x_outer_left * area_outer_left + x_outer_right * area_outer_right)
        + GAUSS_INNER_WEIGHT
        * (x_inner_left * area_inner_left + x_inner_right * area_inner_right)
    )
    return volume, first_moment


def _integrate_cell(nodes, left: float, right: float, first_segment: int):
    volume = 0.0
    first_moment = 0.0
    segment = first_segment
    segment_count = len(nodes) - 1
    while segment < segment_count:
        node_right_x = nodes[segment + 1]["x_m"]
        if node_right_x <= left:
            segment += 1
            continue
        if node_right_x >= right:
            partial_volume, partial_moment = _integrate_segment(nodes, segment, left, right)
            volume += partial_volume
            first_moment += partial_moment
            if node_right_x == right:
                segment += 1
            break
        partial_volume, partial_moment = _integrate_segment(nodes, segment, left, right)
        volume += partial_volume
        first_moment += partial_moment
        segment += 1
    return volume, first_moment, segment


def build_geometry(case: dict[str, Any], cells: int) -> Geometry:
    if cells not in (64, 128, 256, 100, 200, 400):
        raise CaseError("geometry_invalid_cell_count")
    nodes = case["contour"]["nodes"]
    if len(nodes) < 2:
        raise CaseError("contour_requires_two_nodes")
    x_start = nodes[0]["x_m"]
    x_end = nodes[-1]["x_m"]
    span = x_end - x_start
    if span <= 0.0 or not math.isfinite(span):
        raise CaseError("invalid_axial_bounds")

    face_x = np.empty(cells + 1, dtype=np.float64)
    face_area = np.empty(cells + 1, dtype=np.float64)
    divisions = float(cells)
    for index in range(cells + 1):
        fraction = float(index) / divisions
        x = x_start + span * fraction
        radius = _radius_at(nodes, x)
        area = PI * radius * radius
        if area <= 0.0 or not math.isfinite(area):
            raise CaseError("invalid_face_area")
        face_x[index] = x
        face_area[index] = area

    cell_volume = np.empty(cells, dtype=np.float64)
    cell_center = np.empty(cells, dtype=np.float64)
    first_segment = 0
    for index in range(cells):
        left = float(face_x[index])
        right = float(face_x[index + 1])
        volume, moment, first_segment = _integrate_cell(nodes, left, right, first_segment)
        if volume <= 0.0 or not math.isfinite(volume):
            raise CaseError("nonpositive_cell_volume")
        center = moment / volume
        if not math.isfinite(center) or center < left or center > right:
            raise CaseError("invalid_volume_centroid")
        cell_volume[index] = volume
        cell_center[index] = center
    return Geometry(cells, face_x, face_area, cell_volume, cell_center)


# ---------------------------------------------------------------------------
# Scales and normalization (port of q1d_case.fab; f64)
# ---------------------------------------------------------------------------


@dataclass
class Scales:
    throat_radius_m: float
    pressure_Pa: float
    temperature_K: float
    density_kg_m3: float
    velocity_m_s: float
    time_s: float
    area_m2: float
    volume_m3: float
    mass_storage_kg: float
    mass_flow_kg_s: float
    thrust_N: float
    energy_J: float
    energy_rate_W: float


@dataclass
class NormalizedCase:
    cells: int
    gamma: float
    # geometry over the throat reference (f64 here; Faber narrows to f32)
    face_x: np.ndarray  # (F,)
    face_area: np.ndarray  # (F,)
    cell_volume: np.ndarray  # (N,)
    cell_center: np.ndarray  # (N,)
    # SI geometry retained for reporting
    source_geometry: Geometry
    scales: Scales
    ambient_pressure: float  # ambient_pressure_over_p0
    initial_state: np.ndarray  # (3, N) rho, mx, E over the reference scales
    horizon: float  # over t0
    snapshot_interval: float  # over t0
    diagnostic_interval: float  # over t0
    flow_through_time: float  # over t0
    cfl: float
    max_steps: int
    max_retries: int
    steady_enabled: bool


def reference_scales(case: dict[str, Any]) -> Scales:
    gas_constant = float(case["model"]["Rgas_J_kg_K"])
    pressure_scale = float(case["model"]["stagnation_pressure_Pa"])
    temperature_scale = float(case["model"]["stagnation_temperature_K"])
    nodes = case["contour"]["nodes"]
    throat_index = int(case["contour"]["throat_node_index"])
    if throat_index < 0 or throat_index >= len(nodes):
        raise CaseError("throat_node_index_out_of_range")
    throat_radius = float(nodes[throat_index]["radius_m"])
    thermal_product = gas_constant * temperature_scale
    density_scale = pressure_scale / thermal_product
    velocity_scale = math.sqrt(thermal_product)
    time_scale = throat_radius / velocity_scale
    area_scale = throat_radius * throat_radius
    volume_scale = area_scale * throat_radius
    storage_mass_scale = density_scale * volume_scale
    mass_flow_scale = density_scale * velocity_scale * area_scale
    thrust_scale = pressure_scale * area_scale
    energy_scale = pressure_scale * volume_scale
    energy_rate_scale = pressure_scale * velocity_scale * area_scale
    return Scales(
        throat_radius_m=throat_radius,
        pressure_Pa=pressure_scale,
        temperature_K=temperature_scale,
        density_kg_m3=density_scale,
        velocity_m_s=velocity_scale,
        time_s=time_scale,
        area_m2=area_scale,
        volume_m3=volume_scale,
        mass_storage_kg=storage_mass_scale,
        mass_flow_kg_s=mass_flow_scale,
        thrust_N=thrust_scale,
        energy_J=energy_scale,
        energy_rate_W=energy_rate_scale,
    )


def normalize_case(case: dict[str, Any], geometry: Geometry) -> NormalizedCase:
    scales = reference_scales(case)
    gamma = float(case["model"]["gamma"])
    if gamma <= 1.0:
        raise CaseError("gamma_not_above_one")

    face_x = geometry.face_x / scales.throat_radius_m
    face_area = geometry.face_area / scales.area_m2
    cell_volume = geometry.cell_volume / scales.volume_m3
    cell_center = geometry.cell_center / scales.throat_radius_m

    ambient_pressure = float(case["model"]["ambient_pressure_Pa"]) / scales.pressure_Pa

    initial = case["initial_condition"]
    if len(initial["velocity_m_s"]) != 2:
        raise CaseError("invalid_initial_velocity_dimension")
    velocity_r = float(initial["velocity_m_s"][1])
    if velocity_r != 0.0:
        raise CaseError("nonzero_initial_radial_velocity")
    velocity_x = float(initial["velocity_m_s"][0])
    initial_density = float(initial["pressure_Pa"]) / (
        float(case["model"]["Rgas_J_kg_K"]) * float(initial["temperature_K"])
    )
    # primitive_to_conserved_f64 with velocity_r = 0
    momentum_x = initial_density * velocity_x
    kinetic = 0.5 * initial_density * (velocity_x * velocity_x)
    total_energy = float(initial["pressure_Pa"]) / (gamma - 1.0) + kinetic
    rho0 = initial_density / scales.density_kg_m3
    mx0 = momentum_x / (scales.density_kg_m3 * scales.velocity_m_s)
    e0 = total_energy / scales.pressure_Pa

    horizon = float(case["time_control"]["max_physical_time_s"]) / scales.time_s
    snapshot_interval = float(case["time_control"]["snapshot_interval_s"]) / scales.time_s
    diagnostic_interval = float(case["time_control"]["diagnostic_interval_s"]) / scales.time_s
    total_volume = float(np.sum(cell_volume))
    choked_exponent = (gamma + 1.0) / (2.0 * (gamma - 1.0))
    choked_factor = (2.0 / (gamma + 1.0)) ** choked_exponent
    reference_choked = PI * math.sqrt(gamma) * choked_factor
    flow_through_time = total_volume / reference_choked

    cells = geometry.cells
    initial_state = np.empty((3, cells), dtype=np.float64)
    initial_state[0, :] = rho0
    initial_state[1, :] = mx0
    initial_state[2, :] = e0

    return NormalizedCase(
        cells=cells,
        gamma=gamma,
        face_x=face_x,
        face_area=face_area,
        cell_volume=cell_volume,
        cell_center=cell_center,
        source_geometry=geometry,
        scales=scales,
        ambient_pressure=ambient_pressure,
        initial_state=initial_state,
        horizon=horizon,
        snapshot_interval=snapshot_interval,
        diagnostic_interval=diagnostic_interval,
        flow_through_time=flow_through_time,
        cfl=float(case["numerics"]["cfl"]),
        max_steps=int(case["numerics"]["max_steps"]),
        max_retries=int(case["numerics"]["max_retries_per_step"]),
        steady_enabled=case["time_control"]["stop_policy"] == "steady_or_horizon",
    )


def prepare_case(case_path: str, cells: int | None = None) -> NormalizedCase:
    case = load_case(case_path)
    if cells is None:
        cells = selected_cells(case)
    return normalize_case(case, build_geometry(case, cells))


# ---------------------------------------------------------------------------
# Boundary states (port of q1d_boundary.fab; scalar, endpoint cells only)
# ---------------------------------------------------------------------------


def inlet_state(
    rho: float, mx: float, energy: float, gamma: float, p0: float, rho0: float
):
    """Characteristic subsonic-inlet state from one interior conserved state."""
    kinetic = 0.5 * mx * mx / rho
    internal = energy - kinetic
    pressure = (gamma - 1.0) * internal
    velocity = mx / rho
    sound_squared = gamma * pressure / rho
    sound = math.sqrt(sound_squared)
    outgoing = velocity - 2.0 * sound / (gamma - 1.0)
    stagnation_temperature = p0 / rho0
    coefficient_a = gamma + 1.0
    coefficient_b = -2.0 * (gamma - 1.0) * outgoing
    coefficient_c = (
        (gamma - 1.0) * velocity * velocity
        - 4.0 * velocity * sound
        + 4.0 * (sound_squared - gamma * stagnation_temperature) / (gamma - 1.0)
    )
    discriminant = coefficient_b * coefficient_b - 4.0 * coefficient_a * coefficient_c
    discriminant_root = math.sqrt(discriminant)
    small_root = -2.0 * coefficient_c / (coefficient_b + discriminant_root)
    large_root = (-coefficient_b + discriminant_root) / (2.0 * coefficient_a)
    boundary_velocity = small_root if coefficient_b >= 0.0 else large_root
    boundary_temperature = stagnation_temperature - (gamma - 1.0) * boundary_velocity**2 / (2.0 * gamma)
    temperature_ratio = boundary_temperature / stagnation_temperature
    pressure_exponent = gamma / (gamma - 1.0)
    pressure_factor = temperature_ratio**pressure_exponent
    boundary_pressure = p0 * pressure_factor
    boundary_density = boundary_pressure / boundary_temperature
    boundary_momentum = boundary_density * boundary_velocity
    boundary_energy = boundary_pressure / (gamma - 1.0) + 0.5 * boundary_density * boundary_velocity**2
    boundary_sound = math.sqrt(gamma * boundary_pressure / boundary_density)
    valid = (
        rho > 0.0
        and internal > 0.0
        and pressure > 0.0
        and gamma > 1.0
        and p0 > 0.0
        and rho0 > 0.0
        and sound > 0.0
        and stagnation_temperature > 0.0
        and discriminant >= 0.0
        and boundary_temperature > 0.0
        and boundary_pressure > 0.0
        and boundary_density > 0.0
        and boundary_velocity >= 0.0
        and boundary_sound > 0.0
        and boundary_velocity < boundary_sound
    )
    return (boundary_density, boundary_momentum, boundary_energy), valid


def outlet_state(rho: float, mx: float, energy: float, gamma: float, back_pressure: float):
    """Characteristic outlet state (supersonic pass-through or subsonic)."""
    kinetic = 0.5 * mx * mx / rho
    internal = energy - kinetic
    pressure = (gamma - 1.0) * internal
    velocity = mx / rho
    sound = math.sqrt(gamma * pressure / rho)
    density_factor = (back_pressure / pressure) ** (1.0 / gamma)
    boundary_density = rho * density_factor
    boundary_sound = math.sqrt(gamma * back_pressure / boundary_density)
    outgoing = velocity + 2.0 * sound / (gamma - 1.0)
    boundary_velocity = outgoing - 2.0 * boundary_sound / (gamma - 1.0)
    boundary_momentum = boundary_density * boundary_velocity
    boundary_energy = back_pressure / (gamma - 1.0) + 0.5 * boundary_density * boundary_velocity**2
    supersonic = velocity >= sound
    subsonic_valid = (
        back_pressure > 0.0
        and density_factor > 0.0
        and boundary_density > 0.0
        and boundary_sound > 0.0
        and boundary_velocity >= 0.0
        and boundary_velocity < boundary_sound
    )
    valid = (
        rho > 0.0
        and internal > 0.0
        and pressure > 0.0
        and gamma > 1.0
        and velocity >= 0.0
        and sound > 0.0
        and (supersonic or subsonic_valid)
    )
    if supersonic:
        return (rho, mx, energy), valid
    return (boundary_density, boundary_momentum, boundary_energy), valid


# ---------------------------------------------------------------------------
# Spatial operator (port of q1d_device_fields.fab; NumPy-vectorized)
# ---------------------------------------------------------------------------


def _clamped_west(a: np.ndarray) -> np.ndarray:
    out = np.empty_like(a)
    out[0] = a[0]
    out[1:] = a[:-1]
    return out


def _clamped_east(a: np.ndarray) -> np.ndarray:
    out = np.empty_like(a)
    out[:-1] = a[1:]
    out[-1] = a[-1]
    return out


def _limited_slope(q_left, q, q_right, x_left, x, x_right):
    # Endpoint cells have zero distance to their clamped neighbor; the guard
    # selects 0.0 there, mirroring the kernel's `if x ≻ x_left` order. The
    # masked branches still divide, so suppress the warnings they raise.
    with np.errstate(divide="ignore", invalid="ignore"):
        left_gradient = np.where(x > x_left, (q - q_left) / (x - x_left), 0.0)
        right_gradient = np.where(x_right > x, (q_right - q) / (x_right - x), 0.0)
    product = left_gradient * right_gradient
    return np.where(
        product <= 0.0,
        0.0,
        np.where(np.abs(left_gradient) < np.abs(right_gradient), left_gradient, right_gradient),
    )


def _reconstruct_faces(rho, mx, energy, norm: NormalizedCase, order: int):
    """Per-face left/right primitive reconstruction (rho, v, p)."""
    gamma = norm.gamma
    x = norm.cell_center
    p = (gamma - 1.0) * (energy - 0.5 * mx * mx / rho)
    v = mx / rho

    rho_l_cell = _clamped_west(rho)
    rho_r_cell = _clamped_east(rho)
    v_l_cell = _clamped_west(v)
    v_r_cell = _clamped_east(v)
    p_l_cell = _clamped_west(p)
    p_r_cell = _clamped_east(p)
    x_l_cell = _clamped_west(x)
    x_r_cell = _clamped_east(x)

    rho_s = _limited_slope(rho_l_cell, rho, rho_r_cell, x_l_cell, x, x_r_cell)
    v_s = _limited_slope(v_l_cell, v, v_r_cell, x_l_cell, x, x_r_cell)
    p_s = _limited_slope(p_l_cell, p, p_r_cell, x_l_cell, x, x_r_cell)

    left_offset = norm.face_x[:-1] - x
    right_offset = norm.face_x[1:] - x
    factor = np.ones_like(rho)
    for value, slope in ((rho, rho_s), (p, p_s)):
        for offset in (left_offset, right_offset):
            face_value = value + slope * offset
            limiting = face_value <= 0.0
            with np.errstate(divide="ignore", invalid="ignore"):
                bounded = 0.99 * value / (0.0 - slope * offset)
            factor = np.where(limiting & (bounded < factor), bounded, factor)

    def face_values(center_value, component_slope):
        if order == 0:
            return center_value.copy(), center_value.copy()
        left = center_value + factor * component_slope * left_offset
        right = center_value + factor * component_slope * right_offset
        return left, right

    rho_face_l, rho_face_r = face_values(rho, rho_s)
    v_face_l, v_face_r = face_values(v, v_s)
    p_face_l, p_face_r = face_values(p, p_s)
    return p, rho_face_l, v_face_l, p_face_l, rho_face_r, v_face_r, p_face_r


def _conserved(rho, v, p, gamma):
    return rho, rho * v, p / (gamma - 1.0) + 0.5 * rho * v * v


def spatial_operator_np(
    state: np.ndarray, norm: NormalizedCase, order: int = 1
):
    """Returns (rhs (3,N), cell_pressure (N,), face_flux (3,F))."""
    rho, mx, energy = state
    gamma = norm.gamma
    cells = norm.cells
    faces = cells + 1

    p, rho_fl, v_fl, p_fl, rho_fr, v_fr, p_fr = _reconstruct_faces(rho, mx, energy, norm, order)

    # interior face states from reconstructions
    density_left = np.empty(faces)
    momentum_left = np.empty(faces)
    energy_left = np.empty(faces)
    density_right = np.empty(faces)
    momentum_right = np.empty(faces)
    energy_right = np.empty(faces)

    # side 0: face 0 from the inlet; faces 1..N from the right recon of cell face-1
    # side 1: faces 0..N-1 from the left recon of cell face; face N from the outlet
    (inlet_rho, inlet_mx, inlet_e), inlet_valid = inlet_state(
        float(rho[0]), float(mx[0]), float(energy[0]), gamma, 1.0, 1.0
    )
    (outlet_rho, outlet_mx, outlet_e), outlet_valid = outlet_state(
        float(rho[-1]), float(mx[-1]), float(energy[-1]), gamma, float(norm.ambient_pressure)
    )
    if not inlet_valid:
        raise CaseError("inlet_state_invalid")
    if not outlet_valid:
        raise CaseError("outlet_state_invalid")

    density_left[0], momentum_left[0], energy_left[0] = inlet_rho, inlet_mx, inlet_e
    density_left[1:], momentum_left[1:], energy_left[1:] = _conserved(
        rho_fr, v_fr, p_fr, gamma
    )
    density_right[:-1], momentum_right[:-1], energy_right[:-1] = _conserved(
        rho_fl, v_fl, p_fl, gamma
    )
    density_right[-1], momentum_right[-1], energy_right[-1] = outlet_rho, outlet_mx, outlet_e

    # HLLE-Einfeldt per face (port of q1d_flux.fab)
    vl = momentum_left / density_left
    vr = momentum_right / density_right
    pl = (gamma - 1.0) * (energy_left - 0.5 * momentum_left * momentum_left / density_left)
    pr = (gamma - 1.0) * (energy_right - 0.5 * momentum_right * momentum_right / density_right)
    cl = np.sqrt(gamma * pl / density_left)
    cr = np.sqrt(gamma * pr / density_right)
    enthalpy_l = (energy_left + pl) / density_left
    enthalpy_r = (energy_right + pr) / density_right

    sqrt_density_l = np.sqrt(density_left)
    sqrt_density_r = np.sqrt(density_right)
    roe_denominator = sqrt_density_l + sqrt_density_r
    roe_velocity = (sqrt_density_l * vl + sqrt_density_r * vr) / roe_denominator
    roe_enthalpy = (sqrt_density_l * enthalpy_l + sqrt_density_r * enthalpy_r) / roe_denominator
    roe_sound = np.sqrt((gamma - 1.0) * (roe_enthalpy - 0.5 * roe_velocity * roe_velocity))

    speed_left = np.minimum(np.minimum(vl - cl, vr - cr), roe_velocity - roe_sound)
    speed_right = np.maximum(np.maximum(vl + cl, vr + cr), roe_velocity + roe_sound)

    state_left = (density_left, momentum_left, energy_left)
    state_right = (density_right, momentum_right, energy_right)
    flux_left = (momentum_left, momentum_left * vl + pl, vl * (energy_left + pl))
    flux_right = (momentum_right, momentum_right * vr + pr, vr * (energy_right + pr))

    interior = (speed_left < 0.0) & (speed_right > 0.0)
    denom = speed_right - speed_left
    face_flux = np.empty((3, faces))
    for component in range(3):
        star = (
            speed_right * flux_left[component]
            - speed_left * flux_right[component]
            + speed_left * speed_right * (state_right[component] - state_left[component])
        ) / np.where(interior, denom, 1.0)
        flux = np.where(speed_left >= 0.0, flux_left[component], star)
        flux = np.where(speed_right <= 0.0, flux_right[component], flux)
        face_flux[component] = flux

    # residual (port of q1d_residual.fab; momentum uses the p dA face form)
    area_left = norm.face_area[:-1]
    area_right = norm.face_area[1:]
    rhs = np.empty((3, cells))
    rhs[0] = -(area_right * face_flux[0, 1:] - area_left * face_flux[0, :-1]) / norm.cell_volume
    rhs[1] = -(
        area_right * (face_flux[1, 1:] - p) - area_left * (face_flux[1, :-1] - p)
    ) / norm.cell_volume
    rhs[2] = -(area_right * face_flux[2, 1:] - area_left * face_flux[2, :-1]) / norm.cell_volume
    return rhs, p, face_flux


def _state_valid(state: np.ndarray, gamma: float) -> bool:
    rho = state[0]
    mx = state[1]
    energy = state[2]
    if not np.all(np.isfinite(state)) or not np.all(rho > 0.0):
        return False
    kinetic = 0.5 * mx * mx / rho
    internal = energy - kinetic
    pressure = (gamma - 1.0) * internal
    return bool(np.all(np.isfinite(kinetic)) and np.all(internal > 0.0) and np.all(pressure > 0.0))


def _endpoint_valid(state: np.ndarray, norm: NormalizedCase) -> bool:
    gamma = norm.gamma
    _, inlet_ok = inlet_state(
        float(state[0, 0]), float(state[1, 0]), float(state[2, 0]), gamma, 1.0, 1.0
    )
    _, outlet_ok = outlet_state(
        float(state[0, -1]), float(state[1, -1]), float(state[2, -1]), gamma, float(norm.ambient_pressure)
    )
    return inlet_ok and outlet_ok


def _normalized_residual(state, rhs, norm: NormalizedCase) -> float:
    # port of sample_device_state + normalize_residual (f32 sums there, f64 here)
    component_sums = np.sum(norm.cell_volume * np.abs(rhs), axis=1)
    total = float(np.sum(component_sums))
    value = norm.flow_through_time * 0.25 * total / float(np.sum(norm.cell_volume))
    return value


def _outlet_observables(state: np.ndarray, norm: NormalizedCase):
    rho = float(state[0, -1])
    mx = float(state[1, -1])
    energy = float(state[2, -1])
    gamma = norm.gamma
    pressure = (gamma - 1.0) * (energy - 0.5 * mx * mx / rho)
    area = float(norm.face_area[-1])
    mass_flow = mx * area
    thrust = (mx * mx / rho + pressure - float(norm.ambient_pressure)) * area
    return mass_flow, thrust


def _stock_totals(state: np.ndarray, norm: NormalizedCase):
    scales = norm.scales
    mass = float(np.sum(state[0] * norm.cell_volume)) * scales.mass_storage_kg
    momentum = (
        float(np.sum(state[1] * norm.cell_volume))
        * scales.mass_storage_kg
        * scales.velocity_m_s
    )
    energy = float(np.sum(state[2] * norm.cell_volume)) * scales.energy_J
    return mass, momentum, energy


# ---------------------------------------------------------------------------
# Case controller (port of advance_case_batch; NumPy variant)
# ---------------------------------------------------------------------------


@dataclass
class CaseRunResult:
    accepted_steps: int
    rejected_attempts: int
    reached_time: float
    residual_initial: float
    residual_final: float
    terminal_residual: float
    terminal_mass_flow: float  # normalized (x mass_flow_kg_s for SI)
    terminal_thrust: float  # normalized (x thrust_N for SI)
    termination: str
    classification: str
    complete: bool
    accepted_dt: np.ndarray
    retry_counts: np.ndarray
    diagnostic_times: np.ndarray
    diagnostic_residuals: np.ndarray
    diagnostic_mass_flow: np.ndarray  # normalized
    diagnostic_thrust: np.ndarray  # normalized
    snapshot_times: np.ndarray
    snapshot_states: np.ndarray  # (S, 3, N)
    final_state: np.ndarray  # (3, N)


def advance_case_np(
    norm: NormalizedCase,
    state: np.ndarray | None = None,
    segment_steps: int | None = None,
    order: int = 1,
) -> CaseRunResult:
    if state is None:
        state = norm.initial_state.copy()
    else:
        state = state.copy()
    if segment_steps is None:
        segment_steps = norm.max_steps
    cells = norm.cells
    gamma = norm.gamma

    accepted_steps = 0
    rejected_attempts = 0
    segment_steps_taken = 0
    time = 0.0
    next_diagnostic = norm.diagnostic_interval
    next_snapshot = norm.snapshot_interval

    accepted_dt: list[float] = []
    retry_counts: list[int] = []
    diag_times: list[float] = []
    diag_residuals: list[float] = []
    diag_mass_flow: list[float] = []
    diag_thrust: list[float] = []
    snap_times: list[float] = []
    snap_states: list[np.ndarray] = []

    residual_initial = 0.0
    terminal_residual = 0.0
    terminal_mass_flow = 0.0
    terminal_thrust = 0.0
    residual_final = 0.0
    residual_ratio = 0.0

    failed = False
    issue = ""
    termination = "running"
    initial_snapshot_pending = True
    spatial_ready = False

    if not _state_valid(state, gamma):
        return _failed_result(state, "invalid_initial_state", "current_state_invalid")

    while (
        accepted_steps < norm.max_steps
        and segment_steps_taken < segment_steps
        and time < norm.horizon
        and not failed
    ):
        try:
            rhs, cell_p, _ = spatial_operator_np(state, norm, order)
        except CaseError as error:
            failed, issue, termination = True, str(error), "invalid_spatial_operator"
            break
        spatial_ready = True

        initial_due = len(diag_times) == 0
        periodic_due = time >= next_diagnostic
        if initial_due or periodic_due:
            residual = _normalized_residual(state, rhs, norm)
            mass_flow, thrust = _outlet_observables(state, norm)
            if initial_due:
                residual_initial = residual
            residual_final = residual
            terminal_residual = residual
            terminal_mass_flow = mass_flow
            terminal_thrust = thrust
            residual_ratio = 0.0 if residual_initial == 0.0 else residual / residual_initial
            diag_times.append(time)
            diag_residuals.append(residual)
            diag_mass_flow.append(mass_flow)
            diag_thrust.append(thrust)
            if periodic_due:
                next_diagnostic = next_diagnostic + norm.diagnostic_interval

        if initial_snapshot_pending:
            snap_times.append(time)
            snap_states.append(state.copy())
            initial_snapshot_pending = False
        if time >= next_snapshot:
            snap_times.append(time)
            snap_states.append(state.copy())
            next_snapshot = next_snapshot + norm.snapshot_interval

        # CFL timestep clipped to the next event
        rho, mx = state[0], state[1]
        velocity = mx / rho
        pressure = (gamma - 1.0) * (state[2] - 0.5 * mx * mx / rho)
        sound = np.sqrt(gamma * pressure / rho)
        area_left = norm.face_area[:-1]
        area_right = norm.face_area[1:]
        radius = (area_left + area_right) * (np.abs(velocity) + sound) / norm.cell_volume
        active_dt = norm.cfl / float(np.max(radius))

        next_event = min(norm.horizon, next_diagnostic, next_snapshot)
        remaining = next_event - time
        if not math.isfinite(remaining) or remaining <= 0.0:
            failed, issue, termination = True, "event_clock_did_not_advance", "invalid_event_clock"
            break
        if remaining <= active_dt:
            active_dt = remaining

        retries = 0
        accepted = False
        for _attempt in range(9):
            if accepted or failed:
                break
            stage = state + active_dt * rhs
            if not _state_valid(stage, gamma):
                rejected_attempts += 1
                if retries >= norm.max_retries:
                    failed, issue, termination = True, "retry_exhausted", "retry_exhausted"
                    break
                active_dt = active_dt * 0.5
                retries += 1
                continue
            try:
                stage_rhs, _stage_p, _stage_flux = spatial_operator_np(stage, norm, order)
            except CaseError as error:
                failed, issue, termination = True, str(error), "retry_exhausted"
                break
            candidate = 0.5 * (state + stage + active_dt * stage_rhs)
            if not _state_valid(candidate, gamma):
                rejected_attempts += 1
                if retries >= norm.max_retries:
                    failed, issue, termination = True, "retry_exhausted", "retry_exhausted"
                    break
                active_dt = active_dt * 0.5
                retries += 1
                continue
            if not _endpoint_valid(candidate, norm):
                rejected_attempts += 1
                if retries >= norm.max_retries:
                    failed, issue, termination = True, "endpoint_state_invalid", "retry_exhausted"
                    break
                active_dt = active_dt * 0.5
                retries += 1
                continue
            next_time = time + active_dt
            if not math.isfinite(next_time) or next_time <= time:
                failed, issue, termination = True, "accepted_dt_did_not_advance_clock", "invalid_timestep"
                break
            state = candidate
            time = next_time
            accepted_steps += 1
            segment_steps_taken += 1
            accepted_dt.append(active_dt)
            retry_counts.append(retries)
            spatial_ready = False
            accepted = True
        if not accepted and not failed:
            failed, issue, termination = True, "attempt_limit", "attempt_limit"

    if failed:
        return _failed_result(state, termination, issue)

    if not spatial_ready:
        try:
            rhs, cell_p, _ = spatial_operator_np(state, norm, order)
            spatial_ready = True
        except CaseError as error:
            return _failed_result(state, "invalid_final_spatial_operator", str(error))
    if spatial_ready:
        residual = _normalized_residual(state, rhs, norm)
        mass_flow, thrust = _outlet_observables(state, norm)
        residual_final = residual
        terminal_residual = residual
        terminal_mass_flow = mass_flow
        terminal_thrust = thrust
        residual_ratio = 0.0 if residual_initial == 0.0 else residual / residual_initial
        diagnostic_due = time >= next_diagnostic
        physical_terminal = time >= norm.horizon or accepted_steps >= norm.max_steps
        already_recorded = len(diag_times) > 0 and diag_times[-1] == time
        if not already_recorded and (diagnostic_due or physical_terminal):
            diag_times.append(time)
            diag_residuals.append(residual)
            diag_mass_flow.append(mass_flow)
            diag_thrust.append(thrust)
        snapshot_due = time >= next_snapshot
        if snapshot_due and (len(snap_times) == 0 or snap_times[-1] != time):
            snap_times.append(time)
            snap_states.append(state.copy())

    if accepted_steps >= norm.max_steps:
        termination = "max_steps"
        classification = "not_converged"
    elif time >= norm.horizon:
        termination = "horizon"
        classification = "time_dependent"
    elif segment_steps_taken >= segment_steps:
        termination = "segment_limit"
        classification = "not_converged"
    else:
        termination = "invalid_stop_state"
        classification = "not_converged"

    return CaseRunResult(
        accepted_steps=accepted_steps,
        rejected_attempts=rejected_attempts,
        reached_time=time,
        residual_initial=residual_initial,
        residual_final=residual_final,
        terminal_residual=terminal_residual,
        terminal_mass_flow=terminal_mass_flow,
        terminal_thrust=terminal_thrust,
        termination=termination,
        classification=classification,
        complete=False,
        accepted_dt=np.array(accepted_dt),
        retry_counts=np.array(retry_counts, dtype=np.int64),
        diagnostic_times=np.array(diag_times),
        diagnostic_residuals=np.array(diag_residuals),
        diagnostic_mass_flow=np.array(diag_mass_flow),
        diagnostic_thrust=np.array(diag_thrust),
        snapshot_times=np.array(snap_times),
        snapshot_states=np.stack(snap_states) if snap_states else np.empty((0, 3, cells)),
        final_state=state,
    )


def _failed_result(state: np.ndarray, termination: str, issue: str) -> CaseRunResult:
    return CaseRunResult(
        accepted_steps=0,
        rejected_attempts=0,
        reached_time=0.0,
        residual_initial=0.0,
        residual_final=0.0,
        terminal_residual=0.0,
        terminal_mass_flow=0.0,
        terminal_thrust=0.0,
        termination=termination,
        classification="not_converged",
        complete=False,
        accepted_dt=np.empty(0),
        retry_counts=np.empty(0, dtype=np.int64),
        diagnostic_times=np.empty(0),
        diagnostic_residuals=np.empty(0),
        diagnostic_mass_flow=np.empty(0),
        diagnostic_thrust=np.empty(0),
        snapshot_times=np.empty(0),
        snapshot_states=np.empty((0, 3, state.shape[1])),
        final_state=state,
    )


# ---------------------------------------------------------------------------
# Numba variant (whole-loop @njit; same controller, serial by design)
# ---------------------------------------------------------------------------

try:
    from numba import njit
    import numba

    NUMBA_AVAILABLE = True
except ImportError:  # pragma: no cover - documented in reference/README.md
    NUMBA_AVAILABLE = False


def advance_case_numba(norm: NormalizedCase, segment_steps: int, order: int = 1):
    """Compile-and-run the whole controller as one serial @njit function."""
    if not NUMBA_AVAILABLE:
        raise RuntimeError("numba is not importable; the numba variant is unavailable")
    return _advance_case_njit(
        norm.initial_state,
        norm.face_x,
        norm.face_area,
        norm.cell_volume,
        norm.cell_center,
        norm.gamma,
        norm.ambient_pressure,
        norm.horizon,
        norm.diagnostic_interval,
        norm.snapshot_interval,
        norm.cfl,
        float(segment_steps),
        float(norm.max_steps),
        float(norm.max_retries),
        norm.flow_through_time,
        float(order),
    )


if NUMBA_AVAILABLE:

    @njit(cache=False, error_model="numpy")
    def _advance_case_njit(
        initial_state,
        face_x,
        face_area,
        cell_volume,
        cell_center,
        gamma,
        ambient_pressure,
        horizon,
        diagnostic_interval,
        snapshot_interval,
        cfl,
        segment_steps,
        max_steps,
        max_retries,
        flow_through_time,
        order,
    ):
        cells = initial_state.shape[1]
        faces = cells + 1
        state = initial_state.copy()
        stage = np.empty((3, cells))
        stage_rhs = np.empty((3, cells))
        candidate = np.empty((3, cells))
        rhs = np.empty((3, cells))
        cell_p = np.empty(cells)
        flux = np.empty((3, faces))

        # diagnostic history: at most one sample per accepted step, plus endpoints
        diag_capacity = int(segment_steps) + 8
        if diag_capacity < 64:
            diag_capacity = 64
        diag_times = np.empty(diag_capacity)
        diag_residuals = np.empty(diag_capacity)
        diag_mass_flow = np.empty(diag_capacity)
        diag_thrust = np.empty(diag_capacity)
        diag_count = 0

        accepted_steps = 0
        rejected_attempts = 0
        segment_taken = 0
        time = 0.0
        next_diagnostic = diagnostic_interval
        next_snapshot = snapshot_interval
        residual_initial = 0.0
        terminal_residual = 0.0
        terminal_mass_flow = 0.0
        terminal_thrust = 0.0
        failed = False
        spatial_ready = False
        initial_diagnostic_done = False
        initial_snapshot_done = False

        while (
            accepted_steps < max_steps
            and segment_taken < segment_steps
            and time < horizon
            and not failed
        ):
            _spatial_operator_njit(
                state, face_x, face_area, cell_volume, cell_center,
                gamma, ambient_pressure, order, rhs, cell_p, flux,
            )
            spatial_ready = True

            if not initial_diagnostic_done or time >= next_diagnostic:
                residual = _normalized_residual_njit(rhs, cell_volume, flow_through_time)
                mass_flow, thrust = _outlet_observables_njit(state, face_area, gamma, ambient_pressure)
                if not initial_diagnostic_done:
                    residual_initial = residual
                terminal_residual = residual
                terminal_mass_flow = mass_flow
                terminal_thrust = thrust
                diag_times[diag_count] = time
                diag_residuals[diag_count] = residual
                diag_mass_flow[diag_count] = mass_flow
                diag_thrust[diag_count] = thrust
                diag_count += 1
                if not initial_diagnostic_done:
                    initial_diagnostic_done = True
                else:
                    next_diagnostic = next_diagnostic + diagnostic_interval

            if not initial_snapshot_done:
                initial_snapshot_done = True
            if time >= next_snapshot:
                next_snapshot = next_snapshot + snapshot_interval

            # spectral radius -> dt, clipped to the next event
            max_radius = 0.0
            for cell in range(cells):
                rho = state[0, cell]
                mx = state[1, cell]
                energy = state[2, cell]
                pressure = (gamma - 1.0) * (energy - 0.5 * mx * mx / rho)
                sound = math.sqrt(gamma * pressure / rho)
                velocity = mx / rho
                radius = (face_area[cell] + face_area[cell + 1]) * (abs(velocity) + sound) / cell_volume[cell]
                if radius > max_radius:
                    max_radius = radius
            active_dt = cfl / max_radius

            next_event = horizon
            if next_diagnostic < next_event:
                next_event = next_diagnostic
            if next_snapshot < next_event:
                next_event = next_snapshot
            remaining = next_event - time
            if remaining <= 0.0:
                failed = True
                break
            if remaining <= active_dt:
                active_dt = remaining

            retries = 0
            accepted = False
            for _attempt in range(9):
                if accepted or failed:
                    break
                for component in range(3):
                    for cell in range(cells):
                        stage[component, cell] = state[component, cell] + active_dt * rhs[component, cell]
                if not _state_valid_njit(stage, gamma):
                    rejected_attempts += 1
                    if retries >= max_retries:
                        failed = True
                        break
                    active_dt = active_dt * 0.5
                    retries += 1
                    continue
                _spatial_operator_njit(
                    stage, face_x, face_area, cell_volume, cell_center,
                    gamma, ambient_pressure, order, stage_rhs, cell_p, flux,
                )
                for component in range(3):
                    for cell in range(cells):
                        candidate[component, cell] = 0.5 * (
                            state[component, cell] + stage[component, cell]
                            + active_dt * stage_rhs[component, cell]
                        )
                if not _state_valid_njit(candidate, gamma):
                    rejected_attempts += 1
                    if retries >= max_retries:
                        failed = True
                        break
                    active_dt = active_dt * 0.5
                    retries += 1
                    continue
                if not _endpoint_valid_njit(candidate, gamma, ambient_pressure):
                    rejected_attempts += 1
                    if retries >= max_retries:
                        failed = True
                        break
                    active_dt = active_dt * 0.5
                    retries += 1
                    continue
                next_time = time + active_dt
                state = candidate.copy()
                time = next_time
                accepted_steps += 1
                segment_taken += 1
                spatial_ready = False
                accepted = True
            if not accepted and not failed:
                failed = True

        if failed:
            return (
                state, accepted_steps, rejected_attempts, time,
                residual_initial, terminal_residual, terminal_mass_flow, terminal_thrust,
                diag_count, diag_times, diag_residuals, diag_mass_flow, diag_thrust,
                1,
            )

        if not spatial_ready:
            _spatial_operator_njit(
                state, face_x, face_area, cell_volume, cell_center,
                gamma, ambient_pressure, order, rhs, cell_p, flux,
            )
            spatial_ready = True
        residual = _normalized_residual_njit(rhs, cell_volume, flow_through_time)
        mass_flow, thrust = _outlet_observables_njit(state, face_area, gamma, ambient_pressure)
        terminal_residual = residual
        terminal_mass_flow = mass_flow
        terminal_thrust = thrust
        already_recorded = diag_count > 0 and diag_times[diag_count - 1] == time
        diagnostic_due = time >= next_diagnostic
        physical_terminal = time >= horizon or accepted_steps >= max_steps
        if not already_recorded and (diagnostic_due or physical_terminal):
            diag_times[diag_count] = time
            diag_residuals[diag_count] = residual
            diag_mass_flow[diag_count] = mass_flow
            diag_thrust[diag_count] = thrust
            diag_count += 1

        return (
            state, accepted_steps, rejected_attempts, time,
            residual_initial, terminal_residual, terminal_mass_flow, terminal_thrust,
            diag_count, diag_times, diag_residuals, diag_mass_flow, diag_thrust,
            0,
        )

    @njit(cache=False, error_model="numpy")
    def _state_valid_njit(state, gamma):
        cells = state.shape[1]
        for cell in range(cells):
            rho = state[0, cell]
            mx = state[1, cell]
            energy = state[2, cell]
            if not (rho > 0.0) or rho != rho or mx != mx or energy != energy:
                return False
            kinetic = 0.5 * mx * mx / rho
            internal = energy - kinetic
            pressure = (gamma - 1.0) * internal
            if not (internal > 0.0) or not (pressure > 0.0):
                return False
            if internal != internal or pressure != pressure:
                return False
        return True

    @njit(cache=False, error_model="numpy")
    def _endpoint_valid_njit(state, gamma, ambient_pressure):
        ok_inlet = _inlet_state_valid_njit(
            state[0, 0], state[1, 0], state[2, 0], gamma, 1.0, 1.0
        )
        ok_outlet = _outlet_state_valid_njit(
            state[0, state.shape[1] - 1], state[1, state.shape[1] - 1],
            state[2, state.shape[1] - 1], gamma, ambient_pressure,
        )
        return ok_inlet and ok_outlet

    @njit(cache=False, error_model="numpy")
    def _inlet_state_valid_njit(rho, mx, energy, gamma, p0, rho0):
        kinetic = 0.5 * mx * mx / rho
        internal = energy - kinetic
        pressure = (gamma - 1.0) * internal
        velocity = mx / rho
        sound_squared = gamma * pressure / rho
        sound = math.sqrt(sound_squared)
        outgoing = velocity - 2.0 * sound / (gamma - 1.0)
        stagnation_temperature = p0 / rho0
        coefficient_a = gamma + 1.0
        coefficient_b = -2.0 * (gamma - 1.0) * outgoing
        coefficient_c = (
            (gamma - 1.0) * velocity * velocity
            - 4.0 * velocity * sound
            + 4.0 * (sound_squared - gamma * stagnation_temperature) / (gamma - 1.0)
        )
        discriminant = coefficient_b * coefficient_b - 4.0 * coefficient_a * coefficient_c
        discriminant_root = math.sqrt(discriminant)
        small_root = -2.0 * coefficient_c / (coefficient_b + discriminant_root)
        large_root = (-coefficient_b + discriminant_root) / (2.0 * coefficient_a)
        boundary_velocity = small_root if coefficient_b >= 0.0 else large_root
        boundary_temperature = stagnation_temperature - (gamma - 1.0) * boundary_velocity * boundary_velocity / (2.0 * gamma)
        temperature_ratio = boundary_temperature / stagnation_temperature
        pressure_factor = temperature_ratio ** (gamma / (gamma - 1.0))
        boundary_pressure = p0 * pressure_factor
        boundary_density = boundary_pressure / boundary_temperature
        boundary_sound = math.sqrt(gamma * boundary_pressure / boundary_density)
        return (
            rho > 0.0 and internal > 0.0 and pressure > 0.0 and gamma > 1.0
            and p0 > 0.0 and rho0 > 0.0 and sound > 0.0
            and stagnation_temperature > 0.0 and discriminant >= 0.0
            and boundary_temperature > 0.0 and boundary_pressure > 0.0
            and boundary_density > 0.0 and boundary_velocity >= 0.0
            and boundary_sound > 0.0 and boundary_velocity < boundary_sound
        )

    @njit(cache=False, error_model="numpy")
    def _outlet_state_valid_njit(rho, mx, energy, gamma, back_pressure):
        kinetic = 0.5 * mx * mx / rho
        internal = energy - kinetic
        pressure = (gamma - 1.0) * internal
        velocity = mx / rho
        sound = math.sqrt(gamma * pressure / rho)
        density_factor = (back_pressure / pressure) ** (1.0 / gamma)
        boundary_density = rho * density_factor
        boundary_sound = math.sqrt(gamma * back_pressure / boundary_density)
        outgoing = velocity + 2.0 * sound / (gamma - 1.0)
        boundary_velocity = outgoing - 2.0 * boundary_sound / (gamma - 1.0)
        supersonic = velocity >= sound
        subsonic_valid = (
            back_pressure > 0.0 and density_factor > 0.0 and boundary_density > 0.0
            and boundary_sound > 0.0 and boundary_velocity >= 0.0
            and boundary_velocity < boundary_sound
        )
        return (
            rho > 0.0 and internal > 0.0 and pressure > 0.0 and gamma > 1.0
            and velocity >= 0.0 and sound > 0.0 and (supersonic or subsonic_valid)
        )

    @njit(cache=False, error_model="numpy")
    def _normalized_residual_njit(rhs, cell_volume, flow_through_time):
        cells = rhs.shape[1]
        mass_sum = 0.0
        momentum_sum = 0.0
        energy_sum = 0.0
        volume_sum = 0.0
        for cell in range(cells):
            volume = cell_volume[cell]
            mass_sum += volume * abs(rhs[0, cell])
            momentum_sum += volume * abs(rhs[1, cell])
            energy_sum += volume * abs(rhs[2, cell])
            volume_sum += volume
        return flow_through_time * 0.25 * (mass_sum + momentum_sum + energy_sum) / volume_sum

    @njit(cache=False, error_model="numpy")
    def _outlet_observables_njit(state, face_area, gamma, ambient_pressure):
        last = state.shape[1] - 1
        rho = state[0, last]
        mx = state[1, last]
        energy = state[2, last]
        pressure = (gamma - 1.0) * (energy - 0.5 * mx * mx / rho)
        area = face_area[face_area.shape[0] - 1]
        return mx * area, (mx * mx / rho + pressure - ambient_pressure) * area

    @njit(cache=False, error_model="numpy")
    def _spatial_operator_njit(
        state, face_x, face_area, cell_volume, cell_center,
        gamma, ambient_pressure, order, rhs, cell_p, flux,
    ):
        cells = state.shape[1]
        faces = cells + 1

        # primitives
        rho = np.empty(cells)
        vel = np.empty(cells)
        press = np.empty(cells)
        for cell in range(cells):
            r = state[0, cell]
            m = state[1, cell]
            e = state[2, cell]
            rho[cell] = r
            pr = (gamma - 1.0) * (e - 0.5 * m * m / r)
            press[cell] = pr
            vel[cell] = m / r
        for cell in range(cells):
            cell_p[cell] = press[cell]

        # limited slopes (clamped neighbors)
        rho_slope = np.empty(cells)
        vel_slope = np.empty(cells)
        p_slope = np.empty(cells)
        for cell in range(cells):
            west = cell - 1 if cell > 0 else 0
            east = cell + 1 if cell < cells - 1 else cells - 1
            xl = cell_center[west]
            xr = cell_center[east]
            x = cell_center[cell]
            rho_slope[cell] = _limited_slope_njit(rho[west], rho[cell], rho[east], xl, x, xr)
            vel_slope[cell] = _limited_slope_njit(vel[west], vel[cell], vel[east], xl, x, xr)
            p_slope[cell] = _limited_slope_njit(press[west], press[cell], press[east], xl, x, xr)

        # shared positivity factor
        factor = np.ones(cells)
        for cell in range(cells):
            for offset in (face_x[cell] - cell_center[cell], face_x[cell + 1] - cell_center[cell]):
                for value, slope in ((rho[cell], rho_slope[cell]), (press[cell], p_slope[cell])):
                    face_value = value + slope * offset
                    if face_value <= 0.0:
                        bounded = 0.99 * value / (0.0 - slope * offset)
                        if bounded < factor[cell]:
                            factor[cell] = bounded

        # reconstructed face states per cell
        rho_left_c = np.empty(cells)
        vel_left_c = np.empty(cells)
        p_left_c = np.empty(cells)
        rho_right_c = np.empty(cells)
        vel_right_c = np.empty(cells)
        p_right_c = np.empty(cells)
        for cell in range(cells):
            left_offset = face_x[cell] - cell_center[cell]
            right_offset = face_x[cell + 1] - cell_center[cell]
            if order == 1:
                rho_left_c[cell] = rho[cell] + factor[cell] * rho_slope[cell] * left_offset
                vel_left_c[cell] = vel[cell] + factor[cell] * vel_slope[cell] * left_offset
                p_left_c[cell] = press[cell] + factor[cell] * p_slope[cell] * left_offset
                rho_right_c[cell] = rho[cell] + factor[cell] * rho_slope[cell] * right_offset
                vel_right_c[cell] = vel[cell] + factor[cell] * vel_slope[cell] * right_offset
                p_right_c[cell] = press[cell] + factor[cell] * p_slope[cell] * right_offset
            else:
                rho_left_c[cell] = rho[cell]
                vel_left_c[cell] = vel[cell]
                p_left_c[cell] = press[cell]
                rho_right_c[cell] = rho[cell]
                vel_right_c[cell] = vel[cell]
                p_right_c[cell] = press[cell]

        # boundary states from the endpoint cells
        inlet_rho, inlet_mx, inlet_e, inlet_ok = _inlet_state_njit(
            rho[0], state[1, 0], state[2, 0], gamma, 1.0, 1.0
        )
        outlet_rho, outlet_mx, outlet_e, outlet_ok = _outlet_state_njit(
            rho[cells - 1], state[1, cells - 1], state[2, cells - 1], gamma, ambient_pressure
        )
        if not inlet_ok or not outlet_ok:
            return False

        # face conserved states
        d_l = np.empty(faces)
        m_l = np.empty(faces)
        e_l = np.empty(faces)
        d_r = np.empty(faces)
        m_r = np.empty(faces)
        e_r = np.empty(faces)
        d_l[0] = inlet_rho
        m_l[0] = inlet_mx
        e_l[0] = inlet_e
        for face in range(1, faces):
            cell = face - 1
            d_l[face] = rho_right_c[cell]
            m_l[face] = rho_right_c[cell] * vel_right_c[cell]
            e_l[face] = p_right_c[cell] / (gamma - 1.0) + 0.5 * rho_right_c[cell] * vel_right_c[cell] * vel_right_c[cell]
        for face in range(cells):
            d_r[face] = rho_left_c[face]
            m_r[face] = rho_left_c[face] * vel_left_c[face]
            e_r[face] = p_left_c[face] / (gamma - 1.0) + 0.5 * rho_left_c[face] * vel_left_c[face] * vel_left_c[face]
        d_r[faces - 1] = outlet_rho
        m_r[faces - 1] = outlet_mx
        e_r[faces - 1] = outlet_e

        # HLLE-Einfeldt
        s_l = np.empty(faces)
        s_r = np.empty(faces)
        f_l = np.empty((3, faces))
        f_r = np.empty((3, faces))
        u_l = np.empty((3, faces))
        u_r = np.empty((3, faces))
        for face in range(faces):
            dl = d_l[face]
            dr = d_r[face]
            ml = m_l[face]
            mr = m_r[face]
            el = e_l[face]
            er = e_r[face]
            vl = ml / dl
            vr = mr / dr
            pl = (gamma - 1.0) * (el - 0.5 * ml * ml / dl)
            pr = (gamma - 1.0) * (er - 0.5 * mr * mr / dr)
            cl = math.sqrt(gamma * pl / dl)
            cr = math.sqrt(gamma * pr / dr)
            hl = (el + pl) / dl
            hr = (er + pr) / dr
            sq_l = math.sqrt(dl)
            sq_r = math.sqrt(dr)
            denom = sq_l + sq_r
            roe_v = (sq_l * vl + sq_r * vr) / denom
            roe_h = (sq_l * hl + sq_r * hr) / denom
            roe_c = math.sqrt((gamma - 1.0) * (roe_h - 0.5 * roe_v * roe_v))
            speed_left = vl - cl
            if vr - cr < speed_left:
                speed_left = vr - cr
            if roe_v - roe_c < speed_left:
                speed_left = roe_v - roe_c
            speed_right = vl + cl
            if vr + cr > speed_right:
                speed_right = vr + cr
            if roe_v + roe_c > speed_right:
                speed_right = roe_v + roe_c
            s_l[face] = speed_left
            s_r[face] = speed_right
            u_l[0, face] = dl
            u_l[1, face] = ml
            u_l[2, face] = el
            u_r[0, face] = dr
            u_r[1, face] = mr
            u_r[2, face] = er
            f_l[0, face] = ml
            f_l[1, face] = ml * vl + pl
            f_l[2, face] = vl * (el + pl)
            f_r[0, face] = mr
            f_r[1, face] = mr * vr + pr
            f_r[2, face] = vr * (er + pr)

        for component in range(3):
            for face in range(faces):
                if s_l[face] >= 0.0:
                    flux[component, face] = f_l[component, face]
                elif s_r[face] <= 0.0:
                    flux[component, face] = f_r[component, face]
                else:
                    flux[component, face] = (
                        s_r[face] * f_l[component, face]
                        - s_l[face] * f_r[component, face]
                        + s_l[face] * s_r[face] * (u_r[component, face] - u_l[component, face])
                    ) / (s_r[face] - s_l[face])

        # residuals
        for cell in range(cells):
            volume = cell_volume[cell]
            area_left = face_area[cell]
            area_right = face_area[cell + 1]
            rhs[0, cell] = -(area_right * flux[0, cell + 1] - area_left * flux[0, cell]) / volume
            rhs[1, cell] = -(
                area_right * (flux[1, cell + 1] - cell_p[cell])
                - area_left * (flux[1, cell] - cell_p[cell])
            ) / volume
            rhs[2, cell] = -(area_right * flux[2, cell + 1] - area_left * flux[2, cell]) / volume
        return True

    @njit(cache=False, error_model="numpy")
    def _limited_slope_njit(q_left, q, q_right, x_left, x, x_right):
        left_gradient = 0.0
        right_gradient = 0.0
        if x > x_left:
            left_gradient = (q - q_left) / (x - x_left)
        if x_right > x:
            right_gradient = (q_right - q) / (x_right - x)
        if left_gradient * right_gradient <= 0.0:
            return 0.0
        if abs(left_gradient) < abs(right_gradient):
            return left_gradient
        return right_gradient

    @njit(cache=False, error_model="numpy")
    def _inlet_state_njit(rho, mx, energy, gamma, p0, rho0):
        kinetic = 0.5 * mx * mx / rho
        internal = energy - kinetic
        pressure = (gamma - 1.0) * internal
        velocity = mx / rho
        sound_squared = gamma * pressure / rho
        sound = math.sqrt(sound_squared)
        outgoing = velocity - 2.0 * sound / (gamma - 1.0)
        stagnation_temperature = p0 / rho0
        coefficient_a = gamma + 1.0
        coefficient_b = -2.0 * (gamma - 1.0) * outgoing
        coefficient_c = (
            (gamma - 1.0) * velocity * velocity
            - 4.0 * velocity * sound
            + 4.0 * (sound_squared - gamma * stagnation_temperature) / (gamma - 1.0)
        )
        discriminant = coefficient_b * coefficient_b - 4.0 * coefficient_a * coefficient_c
        discriminant_root = math.sqrt(discriminant)
        small_root = -2.0 * coefficient_c / (coefficient_b + discriminant_root)
        large_root = (-coefficient_b + discriminant_root) / (2.0 * coefficient_a)
        boundary_velocity = small_root if coefficient_b >= 0.0 else large_root
        boundary_temperature = stagnation_temperature - (gamma - 1.0) * boundary_velocity * boundary_velocity / (2.0 * gamma)
        pressure_factor = (boundary_temperature / stagnation_temperature) ** (gamma / (gamma - 1.0))
        boundary_pressure = p0 * pressure_factor
        boundary_density = boundary_pressure / boundary_temperature
        boundary_momentum = boundary_density * boundary_velocity
        boundary_energy = boundary_pressure / (gamma - 1.0) + 0.5 * boundary_density * boundary_velocity * boundary_velocity
        boundary_sound = math.sqrt(gamma * boundary_pressure / boundary_density)
        valid = (
            rho > 0.0 and internal > 0.0 and pressure > 0.0 and gamma > 1.0
            and p0 > 0.0 and rho0 > 0.0 and sound > 0.0
            and stagnation_temperature > 0.0 and discriminant >= 0.0
            and boundary_temperature > 0.0 and boundary_pressure > 0.0
            and boundary_density > 0.0 and boundary_velocity >= 0.0
            and boundary_sound > 0.0 and boundary_velocity < boundary_sound
        )
        return boundary_density, boundary_momentum, boundary_energy, valid

    @njit(cache=False, error_model="numpy")
    def _outlet_state_njit(rho, mx, energy, gamma, back_pressure):
        kinetic = 0.5 * mx * mx / rho
        internal = energy - kinetic
        pressure = (gamma - 1.0) * internal
        velocity = mx / rho
        sound = math.sqrt(gamma * pressure / rho)
        density_factor = (back_pressure / pressure) ** (1.0 / gamma)
        boundary_density = rho * density_factor
        boundary_sound = math.sqrt(gamma * back_pressure / boundary_density)
        outgoing = velocity + 2.0 * sound / (gamma - 1.0)
        boundary_velocity = outgoing - 2.0 * boundary_sound / (gamma - 1.0)
        boundary_momentum = boundary_density * boundary_velocity
        boundary_energy = back_pressure / (gamma - 1.0) + 0.5 * boundary_density * boundary_velocity * boundary_velocity
        supersonic = velocity >= sound
        subsonic_valid = (
            back_pressure > 0.0 and density_factor > 0.0 and boundary_density > 0.0
            and boundary_sound > 0.0 and boundary_velocity >= 0.0
            and boundary_velocity < boundary_sound
        )
        valid = (
            rho > 0.0 and internal > 0.0 and pressure > 0.0 and gamma > 1.0
            and velocity >= 0.0 and sound > 0.0 and (supersonic or subsonic_valid)
        )
        if supersonic:
            return rho, mx, energy, valid
        return boundary_density, boundary_momentum, boundary_energy, valid
