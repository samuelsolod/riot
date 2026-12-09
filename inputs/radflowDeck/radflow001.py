#!/usr/bin/env python3
# ========================================================================================
# (C) (or copyright) 2026. Triad National Security, LLC. All rights reserved.
#
# This program was produced under U.S. Government contract 89233218CNA000001 for Los
# Alamos National Laboratory (LANL), which is operated by Triad National Security, LLC
# for the U.S. Department of Energy/National Nuclear Security Administration. All rights
# in the program are reserved by Triad National Security, LLC, and the U.S. Department
# of Energy/National Nuclear Security Administration. The Government is granted for
# itself and others acting on its behalf a nonexclusive, paid-up, irrevocable worldwide
# license in this material to reproduce, prepare derivative works, distribute copies to
# the public, perform publicly and display publicly, and to permit others to do so.
# ========================================================================================
"""
RIOT radiation-flow problem: foam column with Al liner/casing and optional
V-coated glass microballoons.

Radiation transport is selectable:
    transport = "sn"         -> S_n transport (implicit Jacobi solver)
    transport = "diffusion"  -> multigroup diffusion + ionization/electron package

Mesh refinement follows the bubble choice:
    production_bubbles = True   -> adaptive refinement
    production_bubbles = False  -> static refinement

The thin V shell on each bubble is represented one of two ways:
    v_shell_treatment = "smeared"   -> modest numlev; the shell is a sub-cell
                                       volume-fraction smear (regions nlev_max = 6)
    v_shell_treatment = "resolved"  -> numlev chosen so the finest cells are fine enough
                                       to geometrically resolve the V shell, and cells
                                       holding V are refined to that finest level

Bubbles are realized in the 2-D RZ plane one of two ways:
    bubble_mode = "torus"   -> centers placed in the plane and trimmed so the REVOLVED
                               ring volume equals the requested 3-D loading
    bubble_mode = "slice"   -> a true 3-D sphere pack; the RZ plane is a statistical
                               cross-section of it (no trimming)
"""

import math
from itertools import count
from pathlib import Path

import numpy as np
import riot
import singularity_eos as seos
from random_spherical_regions import SphericalRegions, generate_regions_in_cylinder


# ============================================================================
# 1. USER TOGGLES
# ============================================================================
transport = "sn"                 # "sn" or "diffusion"
production_bubbles = True       # True: real V-coated microballoons + adaptive mesh
                                 # False: larger comparable-shell bubbles + static mesh
bubble_scale_factor = 0.2        # only used when production_bubbles = False

# How the thin V shell is represented on the mesh:
#   "smeared"  -> numlev = numlev_smeared; the V shell is captured as a sub-cell
#                 volume-fraction smear (regions nlev_max = regions_nlev_max_smeared).
#   "resolved" -> numlev is raised automatically until the finest cell puts at least
#                 min_cells_across_v_shell cells across the V shell thickness, cells
#                 containing V are refined to the finest level, and the region sub-cell
#                 sampling is reduced to regions_nlev_max_resolved (the mesh itself now
#                 carries the geometry). Much more expensive: the finest cell shrinks,
#                 so the radiation-limited timestep shrinks by the same factor.
v_shell_treatment = "smeared"    # "smeared" or "resolved"
min_cells_across_v_shell = 2     # only used when v_shell_treatment = "resolved"
numlev_resolved_override = None  # set an int to force numlev in resolved mode

include_casing = True
include_fillet = True
include_foam = True
include_bubbles = True
include_cavity = True

# Axial extent actually simulated:
#   "full"      -> the whole column, y0 .. y1   (vertical 0 -> 1.7 mm)
#   "drive_end" -> the drive end only, starting at y0 and running
#                  drive_end_height, snapped so the cells come out exactly square
# The part geometry, the foam-column volume and the bubble realization are ALWAYS
# defined on the full y0..y1 column, so shortening the domain changes neither the
# bubble volume fraction nor the bubble positions in the retained part (same seed).
axial_extent = "full"            # "full" or "drive_end"
drive_end_height = 0.12          # cm, target height for "drive_end" (~1.2 mm)

# Inclusion (microballoon) loading. Its meaning depends on bubble_mode (below):
#   "torus" -> the RING volume fraction of the foam column (each 2-D circle is
#              revolved about the axis into a torus)
#   "slice" -> the 3-D SPHERE packing fraction of the foam column
inclusion_volume_fraction = 0.025     # valid range: 0.025 - 0.077

# How bubbles are realized in the 2-D RZ plane:
#   "torus" -> centers generated in the plane (dimension=2) and trimmed until the
#              REVOLVED ring volume equals inclusion_volume_fraction of the foam
#              column. Preserves the 3-D loading the solver sees (~41 bubbles for
#              production bubbles at 2.5%), but each circle stands for many spheres.
#   "slice" -> a true 3-D sphere pack at inclusion_volume_fraction (dimension=3,
#              ~3500 spheres for production bubbles at 2.5%). The solver only samples
#              the y = 0 plane, so you get a statistical cross-section: ~60
#              polydisperse circles at R > 0. Nothing is trimmed, so the revolved
#              volume fraction the solver actually sees scatters about the target
#              and changes with bubble_seed.
bubble_mode = "torus"            # "torus" or "slice"

# Diffusion only: use an analytic electron EOS instead of the ion EOS
analytic_electrons = False

# Opacity source for the air trapped inside the foam ("foam_air" material)
#   "scsio2" -> foam opacity   |   "air" -> regular air opacity
foam_air_opacity_source = "scsio2"

# ---- Opacity models (per material; unlisted materials use the defaults) ----
#   absorption : "table" | "powerlaw"  (kappa = kappa0 * rho^Rhopower * T^Tpower)
#   scattering : "none" | "constant" | "table"
default_opacity_model = "table"
default_scattering_model = "table"
default_scattering_kappa = 0.3   # cm^2/g, used by "constant" scattering

opacity_model = {
    "air":      "table",
    "foam":     "table",
    "foam_air": "table",
    "v":        "table",
    "glass":    "table",
    "al":       "table",
    "al_liner": "table",
}
scattering_model = {
    "air":      "table",
    "foam":     "table",
    "foam_air": "table",
    "v":        "table",
    "glass":    "table",
    "al":       "table",
    "al_liner": "table",
}
scattering_kappa = {
}

# EOS table (SESAME, Spiner format). Use an ABSOLUTE path: a bare filename is resolved
# against the directory you launch from, both here and when riot reads the input file.
EOS_FILE = "materials.sp5"       # e.g. "/vast/home/ssolod/testProblem/sp5/materials.sp5"

if axial_extent not in ("full", "drive_end"):
    raise ValueError(f"axial_extent must be 'full' or 'drive_end', got '{axial_extent}'")
if transport not in ("sn", "diffusion"):
    raise ValueError(f"transport must be 'sn' or 'diffusion', got '{transport}'")
if bubble_mode not in ("torus", "slice"):
    raise ValueError(f"bubble_mode must be 'torus' or 'slice', got '{bubble_mode}'")
if v_shell_treatment not in ("smeared", "resolved"):
    raise ValueError(
        f"v_shell_treatment must be 'smeared' or 'resolved', got '{v_shell_treatment}'"
    )
if min_cells_across_v_shell <= 0:
    raise ValueError(
        f"min_cells_across_v_shell must be > 0, got {min_cells_across_v_shell}"
    )
if foam_air_opacity_source not in ("scsio2", "air"):
    raise ValueError(
        f"foam_air_opacity_source must be 'scsio2' or 'air', got '{foam_air_opacity_source}'"
    )

INCLUSION_VF_MIN, INCLUSION_VF_MAX = 0.025, 0.077
if not (INCLUSION_VF_MIN <= inclusion_volume_fraction <= INCLUSION_VF_MAX):
    raise ValueError(
        f"inclusion_volume_fraction must be in "
        f"[{INCLUSION_VF_MIN}, {INCLUSION_VF_MAX}], got {inclusion_volume_fraction}"
    )


# ============================================================================
# 2. NUMERICS AND MESH SETTINGS
# ============================================================================
nx1, nx2, nx3 = 128, 256, 1      # nx2 spans the FULL column; see nx2_sim below
nx1block, nx2block, nx3block = 16, 16, 1

x0, x1 = 0.0, 0.085
y0, y1 = -0.085, 0.085           # full column: drive face y0, far end y1
z0, z1 = 0.0, 2 * np.pi

dx_base = (x1 - x0) / nx1        # base-level (level 0) cell size, cm

# Number of refinement levels (numlev) is set in section 3 once the V-shell thickness
# is known; see numlev there. Smeared mode uses numlev_smeared:
#   numlev = 5 puts the finest cell at dx_base / 2^4 = 0.415 um, ~60 cells across a
#   25 um bubble. At that size the 0.1 um V coating is a volume-fraction smear.
# Resolved mode raises numlev until the finest cell resolves the V shell
# (0.1 um coating, 2 cells across -> numlev 9, 0.026 um finest cell).
numlev_smeared = 5

# Sub-cell upsampling depth for the initial region geometry (see setup_mesh):
#   smeared  -> 6: the V shell lives entirely in sub-cell sampling
#   resolved -> 2: the mesh carries the geometry; sampling only cleans up partial cells
regions_nlev_max_smeared = 6
regions_nlev_max_resolved = 2

nghost = 4

refinement = "adaptive" if production_bubbles else "static"
use_multigrid = (transport == "diffusion")   # diffusion solver needs multigrid storage

# Radiation sets the target step: dt_ratio_hyperbolic (1e4) x the light-crossing time
# of the finest cell, ~1.4e-11 s at numlev = 5 (the hydro CFL limit is ~6e-11). It
# scales with the finest cell, so resolved mode (numlev = 9) targets ~16x smaller. The
# driver grows dt by at most 2x per cycle, so starting many decades below the target
# just burns cycles on no physics -- 1e-30 cost ~60 of them.
dt_init = 1e-15
tlim = 6e-9
dt_output = 2e-10
# Checkpoint cadence. 25x dt_output, so ~10 restart files over tlim: frequent enough
# that a wall-clock kill costs little, rare enough that the .rhdf writes (full state,
# not just the output1 variable subset) stay a small fraction of runtime.
dt_restart = 5e-9
ncycle_out = 50

# Shared opacity floors
opac_temp_min = 1.2e4
opac_rho_min = 2e-6

# Diffusion-only
dt_safety_radiation = 1e-1   # temperature_fractional_change_target

# ============================================================================
# 3. GEOMETRY (cm)
# ============================================================================
um = 1.0e-4  # cm per micron

# ---- Bubbles ----
if production_bubbles:
    # Real V-coated silica microballoons
    inner_diameter = 23.0 * um
    outer_diameter = 25.0 * um
    coating_thickness = 0.1 * um
    r_core = 0.5 * inner_diameter
    r_outer = 0.5 * outer_diameter
    r_middle = r_outer - coating_thickness
    bubble_outer_radius = (r_outer, r_outer)
else:
    # Glass and vanadium thicknesses comparable
    r_core = bubble_scale_factor * 0.5 * 1.56e-2
    r_middle = bubble_scale_factor * 0.5 * 1.96e-2
    bubble_outer_radius = (bubble_scale_factor * 0.5 * 2.30e-2,
                           bubble_scale_factor * 0.5 * 2.50e-2)
    r_outer = max(bubble_outer_radius)

# Thickness of the V shell (outer shell between r_middle and r_outer)
v_shell_thickness = r_outer - r_middle


# ---- Mesh refinement depth, set by how the V shell is treated ----
def levels_to_resolve(target_dx):
    """Smallest numlev whose finest cell, dx_base / 2^(numlev-1), is <= target_dx."""
    return 1 + max(0, math.ceil(math.log2(dx_base / target_dx) - 1e-9))


if v_shell_treatment == "resolved":
    if numlev_resolved_override is not None:
        numlev = int(numlev_resolved_override)
    else:
        target_dx = v_shell_thickness / min_cells_across_v_shell
        # Never go coarser than the smeared mesh (matters for the thick
        # production_bubbles = False shells, which are resolved already at numlev 5)
        numlev = max(numlev_smeared, levels_to_resolve(target_dx))
    regions_nlev_max = regions_nlev_max_resolved
else:
    numlev = numlev_smeared
    regions_nlev_max = regions_nlev_max_smeared

dx_finest = dx_base / 2 ** (numlev - 1)
v_cells_across = v_shell_thickness / dx_finest
finest_level = numlev - 1       # level index of the finest cells (base level = 0)

if v_shell_treatment == "resolved" and v_cells_across < min_cells_across_v_shell:
    print(f"[mesh] WARNING: v_shell_treatment='resolved' but only "
          f"{v_cells_across:.2f} cells across the V shell "
          f"(< min_cells_across_v_shell = {min_cells_across_v_shell}); "
          f"numlev = {numlev} is too low (override in effect?)")


margin = 0.01   # regions extend this far past the domain ends, so there are no gaps

# ---- Foam / liner / casing ----
# Drive enters at y = y0 (vertical 0). y_split is 1 mm above the drive face.
#
#   y0 .. y_split (vertical 0 -> 1 mm):
#       0       -> 0.04625  foam
#       0.04625 -> 0.06     low-density air  (cavity_*, below)
#       0.06    -> 0.07     Al sleeve, matid 5, "be" opacity
#       0.07    -> 0.075    collar + fillet arc at the very bottom, matid 4, "be"
#   y_split .. y1 (vertical 1 -> 1.7 mm):
#       0       -> 0.04625  foam
#       0.04625 -> 0.07     Al casing, matid 4, "be" opacity
casing_radius = 0.07
foam_radius = 0.04625
y_split = y0 + 0.1

# Al sleeve at the drive end (matid 5): liner_r_in <= r <= liner_r_out, y <= y_split.
# It sits OUTBOARD of the low-density cavity, so the cavity separates it from the foam.
liner_r_in = 0.06
liner_r_out = casing_radius

# ---- Simulated axial extent (mesh only; see axial_extent in section 1) ----
# Only the mesh is shortened. Everything physical -- part radii, y_split, the foam
# column volume used for the bubble loading, and the bubble positions -- stays tied
# to the full y0..y1 column, so the bubble volume fraction is unchanged.
y_sim_min = y0
if axial_extent == "drive_end":
    # Snap drive_end_height to a whole number of meshblocks of square cells, so
    # dy == dx exactly and the domain clears y_split (the cavity/sleeve top face).
    nx2_sim = max(nx2block,
                  int(round(drive_end_height / dx_base / nx2block)) * nx2block)
    y_sim_max = y_sim_min + nx2_sim * dx_base
    if y_sim_max <= y_split:
        raise ValueError(
            f"drive_end_height = {drive_end_height} cm ends at y = {y_sim_max:.5g}, "
            f"at or below the cavity/sleeve top face y_split = {y_split:.5g}. "
            f"Use a larger value so the domain clears the interface."
        )
else:
    nx2_sim = nx2
    y_sim_max = y1
dy_sim = (y_sim_max - y_sim_min) / nx2_sim

# ---- Low-density ("vacuum") cavity ----
# An explicit annulus, written as its own region placed LAST, so it wins wherever
# it overlaps the liner or the casing. Move the cavity anywhere by editing these
# four numbers only -- no other part of the deck depends on them:
#   cavity_r_in  <= r <= cavity_r_out ,  cavity_y_min <= y <= cavity_y_max
# Current values: the annulus between the foam and the Al sleeve, from the drive
# face up to y_split (vertical 0 -> 1 mm).
cavity_r_in = foam_radius            # 0.04625, outer surface of the foam
cavity_r_out = liner_r_in            # 0.06, inner surface of the Al sleeve
cavity_y_min = y0 - margin           # drive-end face (margin extends past it)
cavity_y_max = y_split               # 1 mm above the drive face
if not (0.0 <= cavity_r_in < cavity_r_out):
    raise ValueError(f"need cavity_r_in < cavity_r_out, got "
                     f"{cavity_r_in} .. {cavity_r_out}")
if not (cavity_y_min < cavity_y_max):
    raise ValueError(f"need cavity_y_min < cavity_y_max, got "
                     f"{cavity_y_min} .. {cavity_y_max}")

# ---- Bottom collar + fillet on the casing outer wall ----
# Solid aluminum: up to y0 + fillet_offset the casing radius is casing_radius +
# fillet_r, then a concave arc of radius fillet_r blends back to casing_radius.
fillet_r = 0.005
fillet_offset = 0.01
fillet_y_start = y0 + fillet_offset
fillet_rc = casing_radius + fillet_r
fillet_yc = fillet_y_start + fillet_r


# ============================================================================
# 4. INITIAL STATE AND FOAM HOMOGENIZATION
# ============================================================================
eV2K = 11604.5
P0 = 1e7
T0 = 300.0
rho_air = 1e-3
rho_vacuum = 1e-6        # g/cm^3, "vacuum" density used for the liner/casing gap
rho_foam_target = 0.06   # g/cm^3, desired homogenized foam density


def eos_density_at_PT(sesame_id, P, T, filename=EOS_FILE):
    """Density of a SESAME table at (P, T).

    The method name/signature can vary between singularity-eos versions; if this
    fails, check help(seos.SpinerEOSDependsRhoT) and adjust.
    """
    eos = seos.SpinerEOSDependsRhoT(filename=filename, matid=sesame_id)
    lambda_ = np.zeros(1)
    rho, _sie = eos.DensityEnergyFromPressureTemperature(P, T, lambda_)
    return rho


def foam_volume_fractions():
    """Foam/air volume fractions giving the target bulk density in P/T equilibrium.

    Rather than forcing rho = rho_foam_target on pure foam (inconsistent with the
    EOS), use the actual EOS densities and solve for the mixture fractions.
    """
    rho_air_eos = eos_density_at_PT(5030, P0, T0)     # air
    rho_foam_eos = eos_density_at_PT(7387, P0, T0)    # SiO2 foam

    f_foam = (rho_foam_target - rho_air_eos) / (rho_foam_eos - rho_air_eos)
    f_air = 1.0 - f_foam
    if not (0.0 < f_foam < 1.0):
        raise ValueError(
            f"Computed foam volume fraction {f_foam:.6f} is outside (0, 1). "
            f"Check rho_foam_target ({rho_foam_target}) against rho_air={rho_air_eos:.6e}, "
            f"rho_foam={rho_foam_eos:.6e} at P0={P0}, T0={T0}."
        )

    m_foam = f_foam * rho_foam_eos
    m_air = f_air * rho_air_eos
    X_foam = m_foam / (m_foam + m_air)
    print(f"[EOS] rho_air(P0,T0)  = {rho_air_eos:.6e} g/cc")
    print(f"[EOS] rho_foam(P0,T0) = {rho_foam_eos:.6e} g/cc")
    print(f"[EOS] target bulk foam density = {rho_foam_target} g/cc")
    print(f"[EOS] -> foam volume fraction = {f_foam:.6f}, air volume fraction = {f_air:.6f}")
    print(f"[EOS] bulk density check = {m_foam + m_air:.6f} g/cc; "
          f"mass fraction foam = {X_foam:.6f}, air = {1 - X_foam:.6f}")
    return f_foam, f_air


f_v_foam, f_v_air = foam_volume_fractions()


# ============================================================================
# 5. RADIATION DRIVE TABLE
# ============================================================================
tev_bc_scale_times = 1.0e-8
tev_bc_scale_temps = 0.9

tev_bc_times = np.array([
    0.00E+00, 1.00E-02, 2.00E-02, 3.00E-02, 4.00E-02, 5.00E-02, 6.00E-02,
    7.00E-02, 8.00E-02, 9.00E-02, 1.00E-01, 1.10E-01, 1.20E-01, 1.30E-01,
    1.40E-01, 1.50E-01, 1.60E-01, 1.70E-01, 1.80E-01, 1.90E-01, 2.00E-01,
    2.10E-01, 2.20E-01, 2.30E-01, 2.40E-01, 2.50E-01, 2.60E-01, 2.70E-01,
    2.80E-01, 2.90E-01, 3.00E-01, 3.10E-01, 3.20E-01, 3.30E-01, 3.40E-01,
    3.50E-01, 3.60E-01, 3.70E-01, 3.80E-01, 3.90E-01, 4.00E-01, 4.10E-01,
    4.20E-01, 4.30E-01, 4.40E-01, 4.50E-01, 4.60E-01, 4.70E-01, 4.80E-01,
    4.90E-01, 5.00E-01, 5.10E-01, 5.20E-01, 5.30E-01, 5.40E-01, 5.50E-01,
    5.60E-01, 5.70E-01, 5.80E-01, 5.90E-01, 6.00E-01, 6.10E-01, 6.20E-01,
    6.30E-01, 6.40E-01, 6.50E-01, 6.60E-01, 6.70E-01, 6.80E-01, 6.90E-01,
    7.00E-01, 7.10E-01, 7.20E-01, 7.30E-01, 7.40E-01, 7.50E-01, 7.60E-01,
    0  # placeholder for the shut-off time, set to 2e-8 s below
])
tev_bc_temps = np.array([
    3.230E+01, 4.420E+01, 7.360E+01, 1.060E+02, 1.360E+02, 1.550E+02, 1.640E+02,
    1.720E+02, 1.770E+02, 1.800E+02, 1.830E+02, 1.860E+02, 1.880E+02, 1.840E+02,
    1.820E+02, 1.800E+02, 1.780E+02, 1.760E+02, 1.740E+02, 1.730E+02, 1.700E+02,
    1.690E+02, 1.670E+02, 1.630E+02, 1.550E+02, 1.470E+02, 1.410E+02, 1.350E+02,
    1.300E+02, 1.290E+02, 1.270E+02, 1.270E+02, 1.270E+02, 1.260E+02, 1.260E+02,
    1.250E+02, 1.220E+02, 1.210E+02, 1.190E+02, 1.160E+02, 1.140E+02, 1.130E+02,
    1.090E+02, 1.060E+02, 1.050E+02, 1.050E+02, 1.060E+02, 1.070E+02, 1.050E+02,
    1.000E+02, 9.750E+01, 9.630E+01, 9.610E+01, 9.380E+01, 9.630E+01, 9.610E+01,
    9.490E+01, 9.650E+01, 9.630E+01, 9.540E+01, 9.560E+01, 9.680E+01, 9.480E+01,
    9.460E+01, 9.540E+01, 9.390E+01, 9.270E+01, 9.140E+01, 9.180E+01, 9.050E+01,
    9.190E+01, 9.120E+01, 8.920E+01, 8.710E+01, 8.580E+01, 8.370E+01, 8.180E+01,
    0  # placeholder for the shut-off temperature, set to T0 below
])

drive_times_s = tev_bc_times * tev_bc_scale_times
drive_temps_K = tev_bc_temps * tev_bc_scale_temps * eV2K
drive_times_s[-1] = 2e-8   # linear ramp-down to ambient at this time
drive_temps_K[-1] = T0     # np.interp holds T0 afterwards


def Tdrive(t):
    return np.interp(t, drive_times_s, drive_temps_K)


# ============================================================================
# 6. BUBBLE PLACEMENT
# ============================================================================
# In 2-D RZ the region masks are only ever sampled at (R, 0, Z): riot's region_pgen
# maps cylindrical coordinates to Cartesian as (x1, 0, x2) -- see to_cartesian() in
# src/riot_pgen/regions.cpp. A sphere therefore only exists in the calculation if it
# straddles the plane y = 0 AND sits at R > 0, and what the solver sees is that circle
# revolved about the axis: a TORUS of volume pi a^2 * (2 pi R_center), where a is the
# circle's radius in the plane.
#
# Two ways to build the bubble set (bubble_mode):
#
# "torus": centers are generated with dimension=2 (all in the y = 0 plane), so every
#   circle has its full radius, and the set is trimmed until the summed ring volume
#   matches inclusion_volume_fraction of the foam column. The solver sees the
#   requested 3-D loading exactly (to within one bubble), but each ring stands in for
#   ~85 spheres, so the realization is statistically coarse.
#
# "slice": centers are generated with dimension=3, a genuine 3-D sphere pack at
#   inclusion_volume_fraction. The y = 0 plane cuts spheres off-center, giving
#   polydisperse circles of apparent radius a = sqrt(r^2 - h^2), h = center offset from
#   the plane. The area fraction of the slice is f on average (Delesse), but the
#   REVOLVED volume fraction is weighted by R_center and scatters with the seed
#   (0.020 - 0.032 for a nominal 0.025). Nothing is trimmed.
bubble_seed = 1215
bubble_surplus = 3.0    # torus mode: oversample by this factor, then trim to the target


def foam_column_volume():
    return np.pi * foam_radius**2 * (y1 - y0)


def ring_volumes(centers, outer_radii):
    """Volume each bubble sweeps when the RZ plane is revolved about the axis."""
    return np.pi * outer_radii**2 * 2.0 * np.pi * centers[:, 0]


def make_torus_bubbles():
    """Bubbles realizing inclusion_volume_fraction as ring volume in the RZ plane.

    dimension=2 samples centers uniformly in x over [-W, W], so about half land at
    R < 0 and never appear in any mask. Those are generated anyway (cheap) and
    dropped here, which leaves the kept centers uniform over [0, W]. Any prefix of
    a non-overlapping set is still non-overlapping, so trimming is safe.
    """
    r_mean = 0.5 * (bubble_outer_radius[0] + bubble_outer_radius[1])
    # Expected ring volume of one visible bubble, using E[R_center] = (R_foam - r)/2
    v_ring_mean = (np.pi * r_mean**2 * 2.0 * np.pi
                   * 0.5 * max(foam_radius - r_mean, 0.0))
    n_visible = inclusion_volume_fraction * foam_column_volume() / v_ring_mean
    count_ = max(2, int(round(2.0 * bubble_surplus * n_visible)))

    reg = generate_regions_in_cylinder(
        count=count_,
        z_min=y0,
        z_max=y1,
        cylinder_radius=foam_radius,
        core_radius=r_core,
        middle_radius=r_middle,
        outer_radius=bubble_outer_radius,
        dimension=2,          # centers in the y = 0 plane, the only plane RZ samples
        non_overlapping=True,
        seed=bubble_seed,
    )

    visible = np.flatnonzero(reg.centers[:, 0] > 0.0)
    if visible.size == 0:
        raise ValueError("no bubbles landed at R > 0; raise bubble_surplus")
    cum_vf = (np.cumsum(ring_volumes(reg.centers[visible], reg.outer_radii[visible]))
              / foam_column_volume())
    if cum_vf[-1] < inclusion_volume_fraction:
        raise ValueError(
            f"all {visible.size} visible bubbles together give a ring volume fraction "
            f"of only {cum_vf[-1]:.4f} < {inclusion_volume_fraction}; "
            f"raise bubble_surplus (currently {bubble_surplus})"
        )
    # Keep k bubbles, where k is whichever of the two straddling counts lands closer
    # to the requested loading (cum_vf[k - 1] is the fraction realized by k bubbles).
    k = max(1, int(np.searchsorted(cum_vf, inclusion_volume_fraction)))
    if k < cum_vf.size and (abs(cum_vf[k] - inclusion_volume_fraction)
                            < abs(cum_vf[k - 1] - inclusion_volume_fraction)):
        k += 1

    sel = visible[:k]
    trimmed = SphericalRegions(
        centers=reg.centers[sel],
        core_radii=reg.core_radii[sel],
        outer_radii=reg.outer_radii[sel],
        middle_radii=None if reg.middle_radii is None else reg.middle_radii[sel],
    )
    return trimmed, count_, cum_vf[k - 1]


def make_slice_bubbles():
    """True 3-D sphere pack at inclusion_volume_fraction; the RZ plane (y = 0) just
    samples a cross-section of it. No trimming, so the revolved loading scatters."""
    r_mean = 0.5 * (bubble_outer_radius[0] + bubble_outer_radius[1])
    v_sphere = 4.0 / 3.0 * np.pi * r_mean**3
    count_ = max(1, int(round(inclusion_volume_fraction * foam_column_volume()
                              / v_sphere)))

    reg = generate_regions_in_cylinder(
        count=count_,
        z_min=y0,
        z_max=y1,
        cylinder_radius=foam_radius,
        core_radius=r_core,
        middle_radius=r_middle,
        outer_radius=bubble_outer_radius,
        dimension=3,          # full 3-D placement; the mask only samples y = 0
        non_overlapping=True,
        seed=bubble_seed,
    )
    return reg, count_


def slice_statistics(reg):
    """Cross-section stats of a 3-D pack cut by the y = 0 plane, R > 0 half only.

    Returns (n_circles, area_fraction, revolved_ring_fraction, sphere_fraction).
    """
    x, h = reg.centers[:, 0], reg.centers[:, 1]
    r = reg.outer_radii
    cut = (np.abs(h) < r) & (x > 0.0)
    a2 = r[cut]**2 - h[cut]**2                      # apparent radius^2 of each circle
    area_frac = np.pi * a2.sum() / (foam_radius * (y1 - y0))
    ring_frac = (np.pi * a2 * 2.0 * np.pi * x[cut]).sum() / foam_column_volume()
    sphere_frac = (4.0 / 3.0 * np.pi * r**3).sum() / foam_column_volume()
    return int(cut.sum()), area_frac, ring_frac, sphere_frac


def make_rz_bubbles():
    """Dispatch on bubble_mode. Returns (regions, n_generated, ring_vf_for_report)."""
    if bubble_mode == "slice":
        reg, count_ = make_slice_bubbles()
        _, _, ring_frac, _ = slice_statistics(reg)
        return reg, count_, ring_frac
    return make_torus_bubbles()


bubble_regions, n_generated, vf_ring = make_rz_bubbles()
n_bubbles = int(bubble_regions.outer_radii.size)

if bubble_mode == "slice":
    n_cut, vf_area, _, vf_sphere = slice_statistics(bubble_regions)
    print(f"[bubbles] mode='slice', production={production_bubbles}: "
          f"{n_bubbles} spheres in 3-D, {n_cut} cut by the y = 0 plane at R > 0")
    print(f"[bubbles]   3-D sphere volume fraction = {vf_sphere:.4f} "
          f"(target {inclusion_volume_fraction:.4f})")
    print(f"[bubbles]   slice area fraction        = {vf_area:.4f}  "
          f"(Delesse: ~ target on average)")
    print(f"[bubbles]   revolved ring fraction     = {vf_ring:.4f}  "
          f"(what the solver sees; scatters with bubble_seed)")
else:
    print(f"[bubbles] mode='torus', production={production_bubbles}: {n_bubbles} bubbles "
          f"in the RZ plane (generated {n_generated}, trimmed to the target loading)")
    print(f"[bubbles] ring volume fraction: target = {inclusion_volume_fraction:.4f}, "
          f"realized = {vf_ring:.4f} (each bubble revolved about the axis, as a "
          f"fraction of the FULL foam column {y0:.4g} .. {y1:.4g}; unaffected by "
          f"axial_extent)")
    # One bubble is a coarse quantum of loading when the bubbles are large: the
    # non-production shells are ~10x the production radius, so a single torus is
    # already a few percent of the column and the target cannot be hit closely. Say so
    # rather than letting the realized number drift from the requested one unremarked.
    _vf_err = abs(vf_ring - inclusion_volume_fraction) / inclusion_volume_fraction
    if _vf_err > 0.10:
        print(f"[bubbles] WARNING: realized loading is {100 * _vf_err:.0f}% off target. "
              f"{n_bubbles} bubble(s) of this size cannot resolve "
              f"{inclusion_volume_fraction:.4f} any more finely"
              + (" (try production_bubbles = True, or a smaller bubble_scale_factor)"
                 if not production_bubbles else ""))


# ============================================================================
# 7. INPUT-FILE BUILDERS
# ============================================================================
OPAC_FILE = "/vast/home/ssolod/testProblem/sp5/combined-opac-ngroups1.sp5"


def setup_run_and_output():
    riot.input("riot", problem="region_pgen", verbose=False)
    riot.input("parthenon/job", problem_id="output/radflow")

    # Variables common to both transport modes
    variables = [
        "c.c.bulk.rho",
        "c.c.bulk.velocity",
        "c.c.bulk.pressure",
        "c.c.bulk.total_material_energy",
        "c.c.bulk.temperature",
        "c.c.mat.volume_fraction",
        "c.m.rho",
        "c.c.mat.rho",
    ]
    if transport == "diffusion":
        variables += [
            "c.m.ionization_zbar",
            "c.c.bulk.electron_number_density",
            "c.c.bulk.electron_internal_energy",
            "c.c.bulk.electron_pressure",
            "c.c.bulk.electron_temperature",
            "c.c.bulk.ion_shear_viscosity",
            "rmg.Eg",
        ]
    else:
        variables += ["c.c.rad.moments"]

    riot.input("parthenon/output1", variables=variables, file_type="hdf5", dt=dt_output)
    riot.input("parthenon/output2", file_type="rst", dt=dt_restart)
    riot.input("parthenon/time", nlim=-1, tlim=tlim, integrator="rk2",
               ncycle_out=ncycle_out, dt_init=dt_init)


def setup_mesh():
    mesh_kwargs = dict(
        nghost=nghost, refinement=refinement, numlevel=numlev,
        nx1=nx1, x1min=x0, x1max=x1, ix1_bc="reflecting", ox1_bc="outflow",
        nx2=nx2_sim, x2min=y_sim_min, x2max=y_sim_max,
        ix2_bc="outflow", ox2_bc="outflow",
        nx3=nx3, x3min=z0, x3max=z1, ix3_bc="periodic", ox3_bc="periodic",
    )
    if use_multigrid:
        mesh_kwargs["multigrid"] = True   # allocate storage for the multigrid solvers
    riot.input("parthenon/mesh", **mesh_kwargs)
    riot.input("parthenon/meshblock", nx1=nx1block, nx2=nx2block, nx3=nx3block)

    # Sub-cell upsampling of initial region geometry, used only to compute cell-level
    # volume fractions -- no mesh is created, so this costs init time and nothing else.
    #
    # SMEARED mode (regions_nlev_max_smeared = 6):
    # nlev_max MUST be > 0 or the mechanism is entirely off: with nlev_max = 0 riot never
    # marks a cell dirty (regions.cpp, set_clean_mask) and every cell is assigned a single
    # region by point-sampling the mask at the CELL CENTER. That makes the 0.1 um V
    # coating a dotted ring of pure, cell-thick V blobs -- at numlev 5 only ~24% of the
    # cells along a bubble perimeter have a center inside the shell, so the V mass comes
    # out about right but the shell has transparent gaps over the other ~76%.
    #
    # nlev_max alone is sufficient here, and nlev_min must stay 0 (see below).
    #
    # The adaptive corner test only subdivides a leaf whose corners disagree, which might
    # seem to risk dropping a coating thinner than a leaf. It does not, because the V shell
    # is sandwiched between glass (inside) and foam (outside): those corners disagree with
    # each other even when no corner lands in V, so the cell subdivides anyway and V is
    # picked up a few levels down. nlev_max = 6 gives 0.415/64 = 0.0065 um subcells, ~15
    # across the coating. A thin feature embedded in a HOMOGENEOUS background would be the
    # case that needs nlev_min, since then the corners agree and nothing triggers.
    #
    # Verified at t = 0 against the nlev_min=0/nlev_max=0 baseline (output_nlev0_baseline):
    #   V cells with vfrac > 0 : 1823 -> 11543, of which fractional 0 -> 11539
    #   mean fractional V vfrac: n/a  -> 0.159
    #   sum of V vfrac         : 1823 -> 1843  (total V volume conserved to 1.1%)
    # 41 bubbles x ~189 level-4 cells per perimeter is ~7750 shell positions, so 11539
    # fractional cells means the ring is now continuous (a 1-2 cell wide partial band)
    # rather than 24%-covered. Costs ~6 s of init; no extra blocks and no change to dt.
    # (Those numbers are for bubble_mode = "torus"; slice mode has a different circle
    # count and size distribution.)
    #
    # RESOLVED mode (regions_nlev_max_resolved = 2):
    # The finest cells are already thinner than ~half the V shell, so the shell is
    # represented by actual cells. A shallow sub-cell sampling is kept only so the cells
    # straddling the shell edges get accurate partial volume fractions instead of
    # cell-center staircasing. Deep sampling would be wasted init time.
    #
    # Do NOT set nlev_min > 0: it aborts at init with "Aborting due to empty cell!"
    # (pte_closure_general.cpp:342). riot bug -- TreeCell::integrate normalizes by
    # set_bounds() over the root cell's own `corner` vector, but fill_leaf_corners() only
    # fills `corner` on childless nodes. nlev_min > 0 calls refine_to() at construction,
    # before corners are filled, so the root has children, `corner` stays empty, bounds
    # come back as +/-1e300, and the cylindrical volume is inf-inf = NaN.
    riot.input("regions", nlev_min=0, nlev_max=regions_nlev_max)


def scat_args(label, opac_material):
    """Scattering-opacity kwargs; independent of the absorption model."""
    model = scattering_model.get(label, default_scattering_model)
    if model == "none":
        return dict(opac_s="none")
    if model == "constant":
        return dict(opac_s="constant",
                    kappa_s=scattering_kappa.get(label, default_scattering_kappa))
    if model == "table":
        return dict(opac_s="table", opac_s_filename=OPAC_FILE, opac_material=opac_material)
    raise ValueError(f"Unknown scattering model '{model}' for '{label}'. "
                     f"Use 'none', 'constant' or 'table'.")


def opac_args(label, opac_material, kappa0, Rhopower=0.0, Tpower=0.0):
    """Absorption + scattering opacity kwargs for one material block."""
    model = opacity_model.get(label, default_opacity_model)
    if model == "table":
        args = dict(opac_material=opac_material, opac_a="table",
                    opac_filename=OPAC_FILE, opac_a_filename=OPAC_FILE)
    elif model == "powerlaw":
        args = dict(opac_a="powerlaw", kappa0_a=kappa0,
                    kappa_Rhopower_a=Rhopower, kappa_Tpower_a=Tpower)
    else:
        raise ValueError(f"Unknown opacity model '{model}' for '{label}'. "
                         f"Use 'table' or 'powerlaw'.")
    args.update(scat_args(label, opac_material))
    return args


def material_levels(label, default_levels):
    """(max_mat_level, max_bnd_level) for a material.

    Smeared mode uses the defaults from the materials table. Resolved mode forces the
    V shell material to the finest level, so every cell containing V (and its boundary
    neighbors) sits on the finest mesh that actually resolves the shell.

    ASSUMPTION: these levels are absolute refinement levels (0 = base mesh,
    numlev - 1 = finest). If riot defines them differently, adjust here.
    """
    if v_shell_treatment == "resolved" and label == "v":
        return (finest_level, finest_level)
    return default_levels


def setup_materials():
    """Define materials 0-6 and their EOS blocks."""
    air_kappa = 4e6
    foam_kappa = 2e3
    solid_kappa = 1e3   # V, glass, Al, Al liner

    # foam_air takes the opacity of either the foam or the air
    if foam_air_opacity_source == "air":
        foam_air_opac_material, foam_air_kappa = "air", air_kappa
    else:
        foam_air_opac_material, foam_air_kappa = "scsio2", foam_kappa

    # (matid, label, eos block, SESAME id, opacity-table entry, power-law kappa0, (mat, bnd) levels)
    # foam_air is the air trapped INSIDE the foam: air EOS, selectable opacity.
    # Background air and bubble voids use the regular "air" material.
    materials = [
        (0, "air",      "air_eos",      5030, "air",                 air_kappa,      (0, 0)),
        (1, "foam",     "foam_eos",     7387, "scsio2",              foam_kappa,     (2, 2)),
        (2, "v",        "v_eos",        2551, "v",                   solid_kappa,    (-1, -1)),
        (3, "glass",    "glass_eos",    7387, "sio2",                solid_kappa,    (-1, -1)),
        (4, "al",       "al_eos",       3720, "be",                  solid_kappa,    (0, 0)),
        (5, "al_liner", "al_liner_eos", 3720, "be",                  solid_kappa,    (0, 0)),
        (6, "foam_air", "foam_air_eos", 5030, foam_air_opac_material, foam_air_kappa, (2, 2)),
    ]

    for matid, label, eos_name, sesame_id, opac_material, kappa0, default_levels in materials:
        mat_lvl, bnd_lvl = material_levels(label, default_levels)
        kwargs = dict(label=label, eos=eos_name,
                      max_mat_level=mat_lvl, max_bnd_level=bnd_lvl)
        if transport == "diffusion":
            kwargs["electron_eos"] = "ele_eos" if analytic_electrons else eos_name
        kwargs.update(opac_args(label, opac_material, kappa0))
        riot.input(f"material{matid}", **kwargs)
        eos_kwargs = dict(eos_type="SpinerEOSDependsRhoT",
                          filename=EOS_FILE, sesame_id=sesame_id)
        if transport == "diffusion":
            # zsplit is only read when physics/ionization is on (see InitializeEOS in
            # src/microphysics/eos_riot.cpp), which is the diffusion branch. Setting it
            # under sn is a silent no-op that parthenon reports as an unused parameter.
            eos_kwargs["zsplit"] = True
        riot.input(eos_name, **eos_kwargs)

        sm = scattering_model.get(label, default_scattering_model)
        sk = (f" (kappa_s = {scattering_kappa.get(label, default_scattering_kappa)} cm^2/g)"
              if sm == "constant" else "")
        print(f"[opacity] {label:9s} -> absorption: "
              f"{opacity_model.get(label, default_opacity_model):9s} scattering: {sm}{sk}"
              f"  levels (mat, bnd) = ({mat_lvl}, {bnd_lvl})")
    print(f"[opacity] foam_air opacity source = '{foam_air_opacity_source}' "
          f"(table entry: {foam_air_opac_material})")

    if transport == "diffusion":
        riot.input("ele_eos", eos_type="IdealGas", Gamma=5. / 3., Cv=6.2e7,
                   mean_atomic_mass=20, mean_atomic_number=10)


def setup_regions():
    """Initial-condition regions. Later regions override earlier ones."""
    ids = count()

    def cyl(name, matid, radius, a0, a1, **state):
        """Solid cylinder; defaults to P/T initialization unless state is given."""
        if not state:
            state = dict(c_m_pressure=P0, c_m_temperature=T0)
        riot.input(f"region{next(ids)}", name=name, mask_type="inside_cylinder", matid=matid,
                   x0=0.0, y0=0.0, z0=a0, x1=0.0, y1=0.0, z1=a1,
                   radius=radius, **state)

    def cyl_mixture(name, matids, vfracs, radius, a0, a1):
        """Multi-material cylinder in P/T equilibrium (volume fractions from the EOS)."""
        m1, m2 = matids
        riot.input(
            f"region{next(ids)}", name=name, mask_type="inside_cylinder",
            x0=0.0, y0=0.0, z0=a0, x1=0.0, y1=0.0, z1=a1,
            radius=radius, matid=matids,
            **{
                f"c_c_mat_volume_fraction_{m1}": vfracs[0],
                f"c_c_mat_volume_fraction_{m2}": vfracs[1],
                f"c_m_pressure_{m1}": P0,
                f"c_m_pressure_{m2}": P0,
                f"c_m_temperature_{m1}": T0,
                f"c_m_temperature_{m2}": T0,
            },
        )

    def python_region(name, matid, **state):
        riot.input(f"region{next(ids)}", name=name, mask_type="python", matid=matid, **state)

    # Background air
    riot.input(f"region{next(ids)}", name="air", mask_type="background", matid=0,
               c_m_pressure=P0, c_m_rho=rho_air)

    # Al casing (+ fillet/collar)
    if include_casing:
        cyl("al_cylinder", 4, casing_radius, y0 - margin, y1 + margin)
        if include_fillet:
            # Collar/fillet on the casing outer wall: aluminum (matid 4, "be" opacity
            # table), same material as the casing itself.
            python_region("al_fillet", 4, c_m_pressure=P0, c_m_temperature=T0)

    if include_foam:
        # Al sleeve at the drive end: solid cylinder to liner_r_out up to y_split.
        # The foam and the cavity carve out its interior, leaving the annulus
        # liner_r_in <= r <= liner_r_out.
        cyl("al_liner_cylinder", 5, liner_r_out, y0 - margin, y_split)

        # Foam (matid 1) + foam_air (matid 6) mixture over the full height
        cyl_mixture("foam_cylinder", [1, 6], [f_v_foam, f_v_air],
                    foam_radius, y0 - margin, y1 + margin)

        # Bubbles: V outer shell, glass inner shell, air void (matid 0)
        if include_bubbles:
            python_region("v_shells", 2, c_m_pressure=P0, c_m_temperature=T0)
            python_region("glass_shells", 3, c_m_pressure=P0, c_m_temperature=T0)
            python_region("voids", 0, c_m_pressure=P0, c_m_rho=rho_air)

    # Low-density cavity, LAST so it overrides whatever it overlaps (liner, casing,
    # foam). Air material (matid 0) at negligible density, initialized cold + tenuous
    # (rho/T) -- setting P0 here instead would make it a hot spot.
    # NOTE: opac_rho_min floors the density used for the absorption coefficient, so
    # this absorbs like air at opac_rho_min rather than being truly transparent. For a
    # transparent void, give it its own material with opac_a="none", opac_s="none".
    if include_cavity:
        python_region("vacuum_cavity", 0, c_m_rho=rho_vacuum, c_m_temperature=T0)


def setup_physics_diffusion():
    riot.input("physics", hydro=True, ionization=True,
               sparse_physics=False, multigroup_diffusion=True)
    riot.input("hydro", recon="plm", cfl=0.8, riemann="hllc", amr_interface=True)

    riot.input("ionization",
               root_tol=1e-3,
               fully_ionized=False,
               electron_ion_coupling=True,
               electron_thermal_conduction=False,
               ion_thermal_conduction=False,
               plasma_viscosity=False)
    riot.input("ionization/linear_solver_params",
               residual_tolerance=1.0e-8,
               max_coarsenings=10000,
               precondition=True,
               max_iterations=200,
               smoother="SRJ2",
               print_per_step=False)

    riot.input("diffusion",
               update_temperature=True,
               nr_tolerance=1.0e-4,
               nriter=30,
               local_nriter=0,
               print_per_nr_step=True,
               print_per_step=True,
               opacity_temp_min=opac_temp_min,
               opacity_rho_min=opac_rho_min,
               a_radiation=7.5657e-15,
               c_light=2.998e10,
               boundary_condition=[
                   "zero_flux",  # inner_x1 (r=0)
                   "zero_flux",  # outer_x1
                   "python",     # inner_x2 (drive face): radiation enters only into foam
                   "zero_flux",  # outer_x2
                   "zero_flux",  # inner_x3 (periodic, unused)
                   "zero_flux",  # outer_x3 (periodic, unused)
               ],
               boundary_T=[T0] * 6,   # unused due to python boundary conditions
               timestep_temperature_scale=opac_temp_min,
               temperature_fractional_change_target=dt_safety_radiation,
               timestep_min_temperature=opac_temp_min,
               cfl=5e5)
    riot.input("diffusion/python_bc", name="rad_bc")
    riot.input("diffusion/linear_solver_params",
               relative_residual_tolerance=1e-9,
               absolute_residual_tolerance=1e-20,
               volume_weight=True,
               max_coarsenings=100000,
               precondition=True,
               preconditioner="Multigrid",
               max_iterations=500,
               presmoother="SRJ1",
               postsmoother="SRJ2",
               block_interior_prolongation="Constant",
               print_per_step=False)


def setup_physics_sn():
    riot.input("physics", hydro=True, radiation_transport=True, sparse_physics=False)
    riot.input("hydro", recon="plm", cfl=0.8, riemann="hllc", amr_interface=True)

    riot.input("radiation_transport",
               do_jacobi=True,          # implicit; robust at large optical depth
               coupling=True,
               affect_fluid=True,       # radiation heats the matter
               nlevel=2,                # for cylindrical geometry N_ang - 4 * nlevel^2
               opac_temp_min=opac_temp_min,
               opac_rho_min=opac_rho_min,
               troot_tol=1e-4,
               troot_max_iter=50)
    riot.input("radiation_transport/jacobi",
               niter_limit=1000,
               err_thr=1.0e-3,
               dt_ratio_hyperbolic=1.0e4,
               verbose=2,
               nreduce_limit=8, reduce_factor=2, ndiverge_limit=20)
    riot.input("radiation_transport/init", initialization="thermal")   # E_r = a T0^4
    # Face BC selection lives in <radiation_transport/bc>; drive details in
    # <radiation_transport/drive>.
    riot.input("radiation_transport/bc", ix2_bc="drive")
    riot.input("radiation_transport/drive",
               drive_source="python",
               force_upwind_flux_bc=True)
    riot.input("radiation_transport/python_bc", name="rad_bc")


def print_geometry():
    """As-built part layout, so placement is visible without running the sim."""
    print(f"[domain] axial_extent = '{axial_extent}': simulating y = {y_sim_min:.5g} "
          f"to {y_sim_max:.5g} cm "
          f"(vertical 0 -> {10 * (y_sim_max - y_sim_min):.4g} mm of the "
          f"{10 * (y1 - y0):.4g} mm column)")
    print(f"[domain] base mesh {nx1} x {nx2_sim} x {nx3}, dx = {1e4 * dx_base:.3f} um, "
          f"dy = {1e4 * dy_sim:.3f} um (aspect {dy_sim / dx_base:.3f})")
    print(f"[mesh] v_shell_treatment = '{v_shell_treatment}': numlev = {numlev}, "
          f"finest cell = {1e4 * dx_finest:.4f} um, "
          f"V shell = {1e4 * v_shell_thickness:.4f} um thick "
          f"({v_cells_across:.2f} finest cells across), "
          f"regions nlev_max = {regions_nlev_max}")
    print(f"[geometry] foam    0 -> {foam_radius} (full height)")
    print(f"[geometry] sleeve  {liner_r_in} -> {liner_r_out} (y <= {y_split:.5g}, matid 5)")
    print(f"[geometry] casing  0 -> {casing_radius} (full height, carved by the above)")
    print(f"[geometry] collar  {casing_radius} -> {fillet_rc:.5g} "
          f"(y0 up to {fillet_y_start:.5g}, then the fillet arc)")
    if include_cavity:
        print(f"[geometry] CAVITY  {cavity_r_in} -> {cavity_r_out} "
              f"(y = {cavity_y_min:.5g} .. {cavity_y_max:.5g}) "
              f"-- overrides any part it overlaps")
    else:
        print("[geometry] CAVITY  disabled (include_cavity = False)")


def make_input():
    print(f"[config] transport={transport}, production_bubbles={production_bubbles}, "
          f"bubble_mode={bubble_mode}, v_shell_treatment={v_shell_treatment}, "
          f"refinement={refinement}, multigrid={use_multigrid}")
    print_geometry()
    setup_run_and_output()
    setup_mesh()
    setup_materials()
    setup_regions()
    if transport == "diffusion":
        setup_physics_diffusion()
    else:
        setup_physics_sn()


# ============================================================================
# 8. PYTHON REGION AND BOUNDARY CLASSES (looked up by name from the input file)
# ============================================================================
class al_fillet:
    def mask(self, pos):
        # Cylinder axis is z; radius is sqrt(x^2 + y^2)
        r = np.sqrt(pos[:, 0] ** 2 + pos[:, 1] ** 2)
        y = pos[:, 2]

        in_r = (r >= casing_radius) & (r <= fillet_rc)
        collar = in_r & (y >= y0) & (y <= fillet_y_start)

        in_arc_box = in_r & (y > fillet_y_start) & (y <= fillet_yc)
        outside_arc = (r - fillet_rc) ** 2 + (y - fillet_yc) ** 2 >= fillet_r ** 2
        return collar | (in_arc_box & outside_arc)


class vacuum_cavity:
    """Low-density annular cavity, cavity_r_in <= r <= cavity_r_out."""

    def mask(self, pos):
        r = np.sqrt(pos[:, 0] ** 2 + pos[:, 1] ** 2)
        y = pos[:, 2]
        return ((r >= cavity_r_in) & (r <= cavity_r_out)
                & (y >= cavity_y_min) & (y <= cavity_y_max))


class v_shells:
    def mask(self, pos):
        return bubble_regions.classify_outer_shell_points(pos)


class glass_shells:
    def mask(self, pos):
        return bubble_regions.classify_inner_shell_points(pos)


class voids:
    def mask(self, pos):
        return bubble_regions.classify_center_points(pos)


class rad_bc:
    """Foam-only radiation drive on the inner x2 face (y = y0)."""

    def rad_temperature(self, t, face, pos, T):
        if face == "inner_x2":
            # Radial (x1) ghost-cell coordinate: self.x if provided, else column 0
            r = pos[:, getattr(self, "x", 0)]
            # Uniform drive across the foam face with a hard cutoff at the foam radius:
            # Tdrive(t) for r <= foam_radius, ambient outside. This replaces a tanh of
            # steepness 100, which smoothed the step over ~foam_radius/100 = 4.6 um
            # (under one 6.64 um base cell, so the two differ only in the single ghost
            # cell straddling r = foam_radius).
            T[:] = np.where(r <= foam_radius, Tdrive(t), T0)
        else:
            T[:] = T0


# ============================================================================
# 9. OPTIONAL DIAGNOSTIC
# ============================================================================
def plot_drive(fname="output/drive_profile.png"):
    """Plot T(t) at the drive face and the radial profile at y = y0."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Path(fname).parent.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))

    # (1) Drive temperature vs time
    ax = axs[0]
    t = np.linspace(0.0, tlim, 2000)
    ax.plot(t * 1e9, Tdrive(t) / eV2K, lw=2, label="Tdrive(t) (interpolated)")
    ax.plot(drive_times_s * 1e9, drive_temps_K / eV2K, "o", ms=3, alpha=0.6, label="table points")
    ax.axhline(T0 / eV2K, color="gray", ls="--", lw=1, label=f"T0 = {T0:g} K")
    ax.set_xlabel("time [ns]")
    ax.set_ylabel("drive temperature [eV]")
    ax.set_title("Drive temperature vs time")
    ax.grid(alpha=0.3)
    ax.legend()

    # (2) Radial profile at the drive face
    ax = axs[1]
    r = np.linspace(0.0, x1, 1000)
    pos = np.zeros((r.size, 3))
    pos[:, 0] = r
    bc = rad_bc()
    for tt in [0.0, 2e-9, 5e-9, 1e-8, 2e-8]:
        Tface = np.empty_like(r)
        bc.rad_temperature(tt, "inner_x2", pos, Tface)
        ax.plot(r * 10, Tface / eV2K, label=f"t = {tt * 1e9:g} ns")
    ax.axvline(foam_radius * 10, color="k", ls=":", lw=1, label="foam radius")
    ax.set_xlabel("r [mm]")
    ax.set_ylabel("drive temperature [eV]")
    ax.set_title("Radial drive profile at y = y0")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    print(f"[drive] wrote {fname}")


if __name__ == "__main__":
    make_input()
    riot.input.generate_input()
    # plot_drive()