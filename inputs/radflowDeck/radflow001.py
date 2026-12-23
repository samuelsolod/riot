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
# This file was made in part with generative AI.
"""RIOT radiation-flow problem: a SiO2 foam column, driven from one end, inside an Al
liner/casing with a low-density cavity, loaded with V-coated glass microballoons.

The geometry (foam, sleeve, casing, collar/fillet, cavity), the foam's SiO2 + trapped
air mixture and the tabular opacities are fixed; edit the constants below to change
them.

Physics (any combination):

    --rad diffusion | sn         multigroup diffusion, or S_n transport (Jacobi)
    --ionization                 electron/ion two-temperature model; radiation couples
                                 to the ELECTRONS (both diffusion and S_n)
    --electron_conduction        Spitzer-Harm electron thermal conduction  } need
    --ion_conduction             Braginskii ion thermal conduction         } --ionization
    --viscosity                  ion (plasma) viscosity                    }

    IMPORTANT -- the coordinate system is a COMPILE-TIME choice in riot
    (PARTHENON_COORDINATES). Pick a binary that matches --dim:

        --dim 3  ->  UniformCartesian    x2 = axial (y), column on x = z = 0
                                         drive on inner_x2
        --dim 2  ->  UniformCylindrical  x1 = R, x2 = axial      drive on inner_x2
        --dim 1  ->  UniformCartesian    x1 = axial (centerline)  drive on inner_x1

    1-D cannot use the cylindrical binary: there 1-D means x1 = R only, i.e. an
    infinitely long column with no axial direction, so the drive face does not exist.
    The 1-D problem is the column centerline: foam (and bubbles) only, since the
    liner, casing and cavity never touch the axis.

    In 3-D the axis is y (as in 2-D, the axial direction is mesh x2), so the z = 0 slice
    of a 3-D run lines up with the 2-D R-y plane. 3-D uses the whole 3-D bubble pack.

    Region masks receive Cartesian sample positions pos (N, 3): (x, y, z) in 3-D,
    (R, 0, Z) in 2-D RZ and (a, 0, 0) in 1-D (see to_cartesian in
    src/riot_pgen/regions.cpp).

Usage::

    python radflow001.py --dim 2 --rad sn
    python radflow001.py --dim 3 --rad sn --nlevels 3
    python radflow001.py --dim 2 --rad diffusion --electron_conduction --viscosity
    python radflow001.py --dim 1 --rad sn --v_shell resolved
    python radflow001.py --help                     # every option, with defaults

Files in this folder:
    radflow001.py                 this deck (also imported by riot at run time for the
                                  python region masks and the drive BC)
    bubbles.py                    builds, saves/loads and classifies the bubble set
    random_spherical_regions.py   sphere packing and point classification
    drive_tev.dat                 drive temperature history
"""

import argparse
import sys
from itertools import count
from pathlib import Path

import numpy as np

# riot imports this file from wherever it runs; make the sibling modules importable.
DECK_DIR = Path(__file__).resolve().parent
if str(DECK_DIR) not in sys.path:
    sys.path.insert(0, str(DECK_DIR))

import bubbles  # noqa: E402  (pure numpy; needed at run time by the masks)

# NOTE: riot and singularity_eos are imported lazily inside make_input(). Everything at
# module level is pure numpy, so riot can import this file cheaply at run time.

# ========================================================================================
# 1. CONSTANTS AND CATALOGS (edit here; meant to stay fixed across a suite of runs)
# ========================================================================================
EV_TO_K = 11604.5

# ---- Ambient state ----
# Everything starts at T0.
#  * Solids and the foam (SiO2 + the air in its pores) are at p0 (--p0); the EOS sets
#    their densities. The pore air shares every foam cell with SiO2, so it must not be too
#    thin: the SiO2 / pore-air density ratio makes those mixed cells stiff (1e3 dyn/cm^2 =
#    1.2e-6 g/cc pore air made the Sn / ionization solves fail; 1 atm = 1.2e-3 runs).
#  * The pure-gas regions (cavity, bubble voids, background) are cold near-vacuum: each
#    at its own density below and T0, so BELOW p0 (~0.085 atm for 1e-4 g/cc). Matching
#    p0 instead would make them ~3500 K, and every gas / solid interface cell would then
#    hold a hot gas and a cold solid that the mixed-cell PTE forces to one temperature
#    (a pressure drop there at t = 0, and Te != Ti in 2T). The pressure jump this leaves
#    against the solids moves them negligibly over the run (glass / Al are ~1e4x denser).
#
# Every region is handed to riot as DENSITY + TEMPERATURE (c_m_rho + c_m_temperature),
# never pressure: the solid / foam densities that give p0 are solved here, once, on the
# total SESAME table. riot then takes the rhoT init path with --no-ionization and the
# rhoTiEquil path with --ionization, which give the same density, T = Ti = Te and total
# energy (the zsplit ion + electron parts sum to the total table). Giving riot p0 instead
# sends the two modes through different (P, T) -> rho root finders (different brackets
# and guesses), which can land on different density branches for the solids.
P0 = 1.01325e6           # dyne/cm^2 (1 atm)
T0 = 273.15              # K
CAVITY_RHO = 1.293e-3        # g/cc, cavity between the foam and the Al sleeve
VOID_RHO = 1.293e-3          # g/cc, bubble voids
BACKGROUND_RHO = 1.293e-3    # g/cc, background air (everything outside the parts)
RHO_FOAM_TARGET = 0.06   # g/cc, homogenized foam (SiO2 + trapped air) bulk density

# ---- Part geometry (cm). Axial coordinate: drive face at AXIAL_MIN. ----
#   AXIAL_MIN .. Y_SPLIT (vertical 0 -> 1 mm):
#       0       -> 0.04625  foam
#       0.04625 -> 0.06     low-density cavity
#       0.06    -> 0.07     Al sleeve (al_liner)
#       0.07    -> 0.075    collar + fillet arc at the very bottom (al)
#   Y_SPLIT .. AXIAL_MAX (vertical 1 -> 1.7 mm):
#       0       -> 0.04625  foam
#       0.04625 -> 0.07     Al casing (al)
R_MAX = 0.085                        # radial domain edge (2-D: R; 3-D: |x|, |z|)
AXIAL_MIN, AXIAL_MAX = -0.085, 0.085  # full column
FOAM_RADIUS = 0.04625
CASING_RADIUS = 0.07
LINER_R_IN, LINER_R_OUT = 0.06, CASING_RADIUS
Y_SPLIT = AXIAL_MIN + 0.1
# Cavity: an explicit annulus placed LAST so it overrides whatever it overlaps. It runs
# from past the drive face up to Y_SPLIT.
CAVITY_R_IN, CAVITY_R_OUT = FOAM_RADIUS, LINER_R_IN
# Collar + fillet on the casing outer wall
FILLET_R = 0.005
FILLET_OFFSET = 0.01
MARGIN = 0.01                        # regions overshoot the domain ends by this much

# ---- Materials ----
# matid : (label, SESAME id, opacity-table entry, (mat, bnd) refinement levels)
# Absorption and scattering both come from the opacity table (OPAC file) entry.
# The foam is a fixed mixture of SiO2 ("foam") and the air trapped in its pores
# ("foam_air": air EOS, SiO2-foam opacity). Background air and bubble voids use "air".
# A level of -1 means the finest level of the run.
MATERIALS = {
    0: ("air",      5030, "air",    (0, 0)),
    1: ("foam",     7387, "scsio2", (2, 2)),
    2: ("v",        2551, "v",      (-1, -1)),
    3: ("glass",    7387, "sio2",   (-1, -1)),
    4: ("al",       3720, "be",     (0, 0)),
    5: ("al_liner", 3720, "be",     (0, 0)),
    6: ("foam_air", 5030, "scsio2", (2, 2)),
}
MATID = {v[0]: k for k, v in MATERIALS.items()}
# Handbook densities (g/cc) of the condensed materials. Used ONLY to bracket the EOS
# density solve at (p0, T0) to within a factor RHO_REF_SPAN, which keeps it on the solid
# branch; the density riot gets is the EOS one. The gases (air, foam_air) are bracketed
# around their ideal-gas density instead.
RHO_REF = {"foam": 2.2, "glass": 2.2, "v": 6.1, "al": 2.7, "al_liner": 2.7}
RHO_REF_SPAN = 2.0
AIR_MOLAR_MASS = 28.96           # g/mol
R_GAS = 8.314462618e7            # erg / (mol K)
OPAC_TEMP_MIN = 1.2e4            # K, floor on the temperature used for opacities
OPAC_RHO_MIN = 2e-6              # g/cc, floor on the density used for opacities

DEFAULT_EOS_FILE = "materials.sp5"
DEFAULT_OPAC_FILE = "/vast/home/ssolod/testProblem/sp5/combined-opac-ngroups1.sp5"

# ---- Mesh ----
NX_RADIAL = 128                  # cells over 0 .. R_MAX (3-D: 2x this over -R..R)
NX_AXIAL = 256                   # axial cells over the FULL column
NX_BLOCK = 16
NGHOST = 4
DX_BASE = R_MAX / NX_RADIAL      # base cell size (square cells), cm
NUMLEV_SMEARED = 5               # finest cell dx/16 = 0.415 um (~60 across a bubble)
# 3-D default: finest cell dx/4 = 1.66 um (~15 across a bubble). The 3-D base mesh is
# already 256^3 = 16.8M cells, and V / glass refine to the finest level around every
# one of the ~3500 bubbles, so numlev 5 is far beyond typical memory. Raise with
# --nlevels if the machine allows.
NUMLEV_3D = 3
# Sub-cell sampling depth for the initial volume fractions. Must be > 0 or a 0.1 um V
# coating comes out as a dotted ring of cell-centre blobs. Do NOT set regions nlev_min
# > 0: it aborts with "empty cell" (pte_closure_general.cpp) because the root TreeCell
# corners are never filled before refine_to().
REGIONS_NLEV_MAX = {"smeared": 6, "resolved": 2}
# 1-D is always a uniform grid (no AMR) at the V-resolved cell size everywhere: the
# numlev that resolves the V shell (9 -> 0.026 um, ~3.9 cells across 0.1 um) applied to
# the whole column, 256 x 2^8 = 65,536 cells. Blocks are larger than in 2-D / 3-D since
# 1-D blocks are cheap; NX_AXIAL x 2^(numlev-1) must stay a multiple of NX_BLOCK_1D.
NX_BLOCK_1D = 256

# ---- Run control ----
# Radiation sets the step (dt_ratio_hyperbolic x the light-crossing time of the finest
# cell, ~1.4e-11 s at numlev 5). dt grows at most 2x per cycle, so dt_init far below
# that only burns cycles.
DT_INIT = 1e-15
TLIM = 2.4e-8
DT_OUTPUT = 2e-10
DT_RESTART = 2e-9
NCYCLE_OUT = 50

# ---- Radiation drive (time history in drive_tev.dat) ----
DRIVE_FILE = DECK_DIR / "drive_tev.dat"
DRIVE_TIME_SCALE = 1.0e-8        # table time unit -> s
DRIVE_TEMP_SCALE = 0.9           # multiplies the table temperatures
DRIVE_OFF_TIME = 2e-8            # s, linear ramp to T0 after the last row


# ========================================================================================
# 2. ARGUMENTS
# ========================================================================================
def build_parser():
    p = argparse.ArgumentParser(
        description="Radiation-flow foam column input deck.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    on_off = argparse.BooleanOptionalAction

    g = p.add_argument_group("riot fidelities")
    g.add_argument("--dim", type=int, required=True, choices=[1, 2, 3],
                   help="1 = Cartesian centerline, 2 = RZ, 3 = Cartesian "
                        "(must match the binary)")
    g.add_argument("--rad", required=True, choices=["diffusion", "sn"],
                   help="Radiation model")
    g.add_argument("--sn_nlevel", type=int, default=1,
                   help="S_n angular level (latlon: 4*n^2 angles in RZ, "
                        "8*n^2 in Cartesian 1-D/3-D)")
    g.add_argument("--nlevels", type=int, default=None,
                   help="Force the number of mesh levels (default: set by --v_shell). "
                        "1-D: the uniform grid uses this level's cell size everywhere")
    g.add_argument("--tlim", type=float, default=TLIM, help="End time (s)")

    g = p.add_argument_group("initial state")
    g.add_argument("--p0", type=float, default=P0,
                   help="Initial pressure of the solids and foam (sets their densities, "
                        "incl. the foam pore air), dyne/cm^2 (1 atm = 1.01325e6). The "
                        "pure-gas regions are at T0 and their own density instead")

    g = p.add_argument_group("electron / ion physics")
    g.add_argument("--ionization", action=on_off, default=True,
                   help="Two-temperature ionization package")
    g.add_argument("--electron_ion_coupling", action=on_off, default=True)
    g.add_argument("--electron_conduction", action=on_off, default=False)
    g.add_argument("--ion_conduction", action=on_off, default=False)
    g.add_argument("--viscosity", action=on_off, default=False,
                   help="Ion (plasma) viscosity")
    g.add_argument("--analytic_electrons", action=on_off, default=False,
                   help="Ideal-gas electron EOS instead of the tabular one")

    g = p.add_argument_group("microballoons")
    g.add_argument("--production_bubbles", action=on_off, default=True,
                   help="Real 25 um V-coated microballoons (else scaled bubbles with "
                        "comparable shells, and a static mesh)")
    g.add_argument("--bubble_scale_factor", type=float, default=0.2,
                   help="Size of the non-production bubbles")
    g.add_argument("--inclusion_volume_fraction", type=float, default=0.025,
                   help="3-D bubble loading of the foam column (0.025 - 0.077)")
    g.add_argument("--v_shell", choices=["smeared", "resolved"], default="smeared",
                   help="smeared: sub-cell volume fractions; resolved: refine until the "
                        "V shell is resolved (much smaller dt). 1-D is always resolved")
    g.add_argument("--min_cells_across_v_shell", type=float, default=2.0)

    g = p.add_argument_group("files")
    g.add_argument("--eos_file", default=DEFAULT_EOS_FILE,
                   help="SESAME (Spiner) table; written to the .rin as an absolute path")
    g.add_argument("--opac_file", default=DEFAULT_OPAC_FILE)
    g.add_argument("--rin", default=str(DECK_DIR / "radflow001.rin"),
                   help="Input file to write (bubbles go next to it as *_bubbles.npz)")
    g.add_argument("--problem_id", default="output/radflow")
    g.add_argument("--plot_drive", action="store_true",
                   help="Also write output/drive_profile.png")
    return p


def resolve_args(args):
    """Fill dimension-dependent defaults and reject inconsistent combinations."""
    if not args.ionization:
        needs = [f"--{n}" for n in ("electron_conduction", "ion_conduction", "viscosity",
                                    "analytic_electrons") if getattr(args, n)]
        if needs:
            raise SystemExit(f"{', '.join(needs)} require(s) --ionization")
    if not 0.025 <= args.inclusion_volume_fraction <= 0.077:
        raise SystemExit("--inclusion_volume_fraction must be in [0.025, 0.077]")
    if args.min_cells_across_v_shell <= 0:
        raise SystemExit("--min_cells_across_v_shell must be > 0")
    args.eos_file = str(Path(args.eos_file).expanduser().resolve())
    args.opac_file = str(Path(args.opac_file).expanduser().resolve())
    return args


# ========================================================================================
# 3. DERIVED GEOMETRY AND MESH
# ========================================================================================
def build_geometry(args):
    """Mesh extents, refinement depth and the bubble spec, as one dict."""
    geo = {}
    spec = bubbles.bubble_spec(
        args.production_bubbles, args.bubble_scale_factor,
        foam_radius=FOAM_RADIUS, z_min=AXIAL_MIN, z_max=AXIAL_MAX,
        volume_fraction=args.inclusion_volume_fraction)
    geo["spec"] = spec

    # ---- refinement depth, set by how the V shell is represented ----
    def levels_to_resolve(target_dx):
        return 1 + max(0, int(np.ceil(np.log2(DX_BASE / target_dx) - 1e-9)))

    v_shell = "resolved" if args.dim == 1 else args.v_shell
    if args.nlevels is not None:
        numlev = args.nlevels
    elif v_shell == "resolved":
        numlev = max(NUMLEV_SMEARED, levels_to_resolve(
            spec.v_shell_thickness / args.min_cells_across_v_shell))
    else:
        numlev = NUMLEV_3D if args.dim == 3 else NUMLEV_SMEARED
    geo.update(v_shell=v_shell, numlev=numlev, finest_level=numlev - 1,
               dx_finest=DX_BASE / 2 ** (numlev - 1),
               regions_nlev_max=REGIONS_NLEV_MAX[v_shell],
               refinement="adaptive" if args.production_bubbles else "static")
    geo["v_cells_across"] = spec.v_shell_thickness / geo["dx_finest"]
    if v_shell == "resolved" and geo["v_cells_across"] < args.min_cells_across_v_shell:
        print(f"[mesh] WARNING: only {geo['v_cells_across']:.2f} cells across the V "
              f"shell; --nlevels {numlev} is too low to resolve it")

    # ---- mesh blocks ----
    axial = dict(nx=NX_AXIAL, xmin=AXIAL_MIN, xmax=AXIAL_MAX, ibc="outflow", obc="outflow")
    if args.dim == 3:
        # Column along y, centered on x = z = 0; same base cell size as 2-D
        x1 = dict(nx=2 * NX_RADIAL, xmin=-R_MAX, xmax=R_MAX, ibc="outflow", obc="outflow")
        x2 = axial
        x3 = dict(x1)
    elif args.dim == 2:
        x1 = dict(nx=NX_RADIAL, xmin=0.0, xmax=R_MAX, ibc="reflecting", obc="outflow")
        x2 = axial
        x3 = dict(nx=1, xmin=0.0, xmax=2 * np.pi, ibc="periodic", obc="periodic")
    else:
        x1 = axial
        x2 = dict(nx=1, xmin=-0.5, xmax=0.5, ibc="periodic", obc="periodic")
        x3 = dict(nx=1, xmin=-0.5, xmax=0.5, ibc="periodic", obc="periodic")
    geo["mesh"] = {}
    for n, d in ((1, x1), (2, x2), (3, x3)):
        geo["mesh"].update({f"nx{n}": d["nx"], f"x{n}min": d["xmin"],
                            f"x{n}max": d["xmax"], f"ix{n}_bc": d["ibc"],
                            f"ox{n}_bc": d["obc"]})
    geo["meshblock"] = {f"nx{n}": NX_BLOCK if n <= args.dim else 1 for n in (1, 2, 3)}
    if args.dim == 1:
        # Uniform grid at the finest cell size; no refinement
        geo["mesh"]["nx1"] = NX_AXIAL * 2 ** (numlev - 1)
        geo["meshblock"]["nx1"] = min(NX_BLOCK_1D, geo["mesh"]["nx1"])
        if geo["mesh"]["nx1"] % geo["meshblock"]["nx1"]:
            raise SystemExit(f"1-D: {geo['mesh']['nx1']} cells is not a multiple of "
                             f"the {geo['meshblock']['nx1']}-cell block size")
        geo.update(numlev=1, refinement="none", uniform_level=numlev)

    # Face the drive enters through, in riot's naming and as an index into the
    # [ix1, ox1, ix2, ox2, ix3, ox3] list the diffusion package uses.
    geo["drive_face"] = "inner_x1" if args.dim == 1 else "inner_x2"
    geo["drive_face_index"] = 0 if args.dim == 1 else 2
    geo["base_cells"] = int(np.prod([geo["mesh"][f"nx{n}"] for n in (1, 2, 3)]))
    return geo


def density_at(eos_file, label, p, T, rho_ref, span):
    """Density (g/cc) of material `label` at pressure p and temperature T: bisection in
    log rho over rho_ref/span .. rho_ref*span, so the root found is the one on the branch
    rho_ref sits on (the condensed one for solids)."""
    import singularity_eos as seos
    eos = seos.SpinerEOSDependsRhoT(filename=eos_file, matid=MATERIALS[MATID[label]][1])
    lam = np.zeros(1)

    def dp(rho):
        return float(eos.PressureFromDensityTemperature(rho, T, lam)) - p

    lo, hi = rho_ref / span, rho_ref * span
    if dp(lo) > 0.0 or dp(hi) < 0.0:
        raise SystemExit(
            f"[EOS] {label}: P(rho, T={T:g} K) does not cross p = {p:.4g} between "
            f"{lo:.4g} and {hi:.4g} g/cc (P = {dp(lo) + p:.4g} .. {dp(hi) + p:.4g}); "
            f"check its reference density / SESAME id")
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        if dp(mid) > 0.0:
            hi = mid
        else:
            lo = mid
    return np.sqrt(lo * hi)


def ambient_densities(eos_file, p0):
    """{label: density} of every material at (p0, T0), from the EOS."""
    rho_ideal_air = p0 * AIR_MOLAR_MASS / (R_GAS * T0)
    rho = {}
    for label in MATID:
        if label in RHO_REF:
            rho[label] = density_at(eos_file, label, p0, T0, RHO_REF[label], RHO_REF_SPAN)
            ref = f"(reference {RHO_REF[label]:g})"
        else:   # air EOS: bracket around the ideal-gas density
            rho[label] = density_at(eos_file, label, p0, T0, rho_ideal_air, 10.0)
            ref = f"(ideal gas {rho_ideal_air:.4e})"
        print(f"[EOS] {label:9s} rho = {rho[label]:.6e} g/cc at p0 = {p0:.4g}, "
              f"T0 = {T0:g} K {ref}")
    return rho


def foam_volume_fractions(rho):
    """Foam / trapped-air volume fractions giving RHO_FOAM_TARGET, from the (p0, T0) EOS
    densities in `rho` (ambient_densities) rather than forcing the target density onto
    pure foam."""
    rho_air, rho_foam = rho["foam_air"], rho["foam"]
    f_foam = (RHO_FOAM_TARGET - rho_air) / (rho_foam - rho_air)
    if not 0.0 < f_foam < 1.0:
        raise SystemExit(f"foam volume fraction {f_foam:.6f} is outside (0, 1): check "
                         f"RHO_FOAM_TARGET against rho_air={rho_air:.4e}, "
                         f"rho_foam={rho_foam:.4e}")
    print(f"[EOS] foam / air volume fractions {f_foam:.6f} / {1 - f_foam:.6f}")
    m_foam, m_air = f_foam * rho_foam, (1.0 - f_foam) * rho_air
    print(f"[EOS] bulk density check = {m_foam + m_air:.6f} g/cc "
          f"(target {RHO_FOAM_TARGET}); air mass fraction = {m_air / (m_foam + m_air):.3e}")
    return f_foam, 1.0 - f_foam


def gas_state(eos_file, rho, p0, label="air"):
    """Region state of a cold pure-gas region: air at density rho and T0. Prints the
    pressure that gives (for the record; it is below p0 for near-vacuum gas)."""
    import singularity_eos as seos
    eos = seos.SpinerEOSDependsRhoT(filename=eos_file, matid=MATERIALS[MATID["air"]][1])
    p = float(eos.PressureFromDensityTemperature(rho, T0, np.zeros(1)))
    print(f"[EOS] {label}: rho = {rho:.4g} g/cc at T0 = {T0:g} K -> P = {p:.4g} "
          f"dyne/cm^2 ({p / p0:.3g} p0)")
    return dict(c_m_rho=rho, c_m_temperature=T0)


# ========================================================================================
# 4. DECK CONSTRUCTION
# ========================================================================================
def uses_multigrid(args):
    """Diffusion and the conduction solves need the multigrid mesh storage."""
    return args.rad == "diffusion" or (
        args.ionization and (args.electron_conduction or args.ion_conduction))


def output_variables(args):
    variables = ["c.c.bulk.rho", "c.c.bulk.velocity", "c.c.bulk.pressure",
                 "c.c.bulk.total_material_energy", "c.c.bulk.temperature",
                 "c.c.mat.volume_fraction", "c.m.rho", "c.c.mat.rho"]
    if args.rad == "diffusion":
        variables.append("rmg.Eg")
    elif args.rad == "sn":
        variables.append("c.c.rad.moments")
    if args.ionization:
        variables += ["c.m.ionization_zbar", "c.c.bulk.electron_number_density",
                      "c.c.bulk.electron_internal_energy", "c.c.bulk.electron_pressure",
                      "c.c.bulk.electron_temperature", "c.c.bulk.ion_shear_viscosity"]
    return variables


def setup_materials(riot, args, levels=None):
    """material0..6 and their EOS blocks. levels: optional {label: (mat, bnd)} override
    of the refinement levels in MATERIALS (only max_bnd_level drives refinement; see
    Hydro::CheckRefinement)."""
    levels = levels or {}
    for matid, (label, sesame_id, opac_entry, lev) in MATERIALS.items():
        lev = levels.get(label, lev)
        eos_name = f"{label}_eos"
        kwargs = dict(label=label, eos=eos_name,
                      max_mat_level=lev[0], max_bnd_level=lev[1],
                      opac_material=opac_entry, opac_a="table", opac_s="table",
                      opac_filename=args.opac_file, opac_a_filename=args.opac_file,
                      opac_s_filename=args.opac_file)
        eos_kwargs = dict(eos_type="SpinerEOSDependsRhoT", filename=args.eos_file,
                          sesame_id=sesame_id)
        if args.ionization:
            kwargs["electron_eos"] = "ele_eos" if args.analytic_electrons else eos_name
            eos_kwargs["zsplit"] = True    # only read when ionization is on
        riot.input(f"material{matid}", **kwargs)
        riot.input(eos_name, **eos_kwargs)
    if args.ionization and args.analytic_electrons:
        riot.input("ele_eos", eos_type="IdealGas", Gamma=5. / 3., Cv=6.2e7,
                   mean_atomic_mass=20, mean_atomic_number=10)


def setup_physics(riot, args, dim, drive_face, drive_face_index, drive_radius):
    """Physics blocks. args.rad may be "diffusion", "sn" or "none" (hydro only)."""
    riot.input("physics", hydro=True, ionization=args.ionization,
               multigroup_diffusion=(args.rad == "diffusion"),
               radiation_transport=(args.rad == "sn"), sparse_physics=False)
    riot.input("hydro", recon="plm", cfl=0.8, riemann="hllc", amr_interface=True)
    if args.ionization:
        setup_ionization(riot, args)
    if args.rad == "none":
        return
    if args.rad == "diffusion":
        setup_diffusion(riot, drive_face_index)
    else:
        setup_sn(riot, args, drive_face_index)
    # Drive BC (shared by both radiation packages); driven inside drive_radius
    riot.input("rad_bc/params", drive_face=drive_face, dim=dim,
               foam_radius=drive_radius, T0=T0, drive_file=str(DRIVE_FILE),
               time_scale=DRIVE_TIME_SCALE, temp_scale=DRIVE_TEMP_SCALE,
               off_time=DRIVE_OFF_TIME)


def make_input(args):
    import riot

    geo = build_geometry(args)
    rin = Path(args.rin).resolve()
    bubble_file = rin.with_name(rin.stem + "_bubbles.npz")
    print(f"[config] {args.dim}-D, rad={args.rad}, ionization={args.ionization} "
          f"(e-cond={args.electron_conduction}, i-cond={args.ion_conduction}, "
          f"visc={args.viscosity}), refinement={geo['refinement']}, "
          f"multigrid={uses_multigrid(args)}")

    # --- run control and output --------------------------------------------------------
    riot.input("riot", problem="region_pgen", verbose=False)
    riot.input("parthenon/job", problem_id=args.problem_id)
    riot.input("parthenon/output1", variables=output_variables(args), file_type="hdf5",
               dt=DT_OUTPUT, hdf5_compression_level = 0)
    riot.input("parthenon/output2", file_type="rst", dt=DT_RESTART)
    riot.input("parthenon/time", nlim=-1, tlim=args.tlim, integrator="rk2",
               ncycle_out=NCYCLE_OUT, dt_init=DT_INIT)

    # --- mesh --------------------------------------------------------------------------
    riot.input("parthenon/mesh", nghost=NGHOST, refinement=geo["refinement"],
               numlevel=geo["numlev"], **geo["mesh"],
               **({"multigrid": True} if uses_multigrid(args) else {}))
    riot.input("parthenon/meshblock", **geo["meshblock"])
    riot.input("regions", nlev_min=0, nlev_max=geo["regions_nlev_max"])

    # --- materials, regions (later regions override earlier ones), physics -------------
    setup_materials(riot, args)
    setup_regions(riot, args, geo, bubble_file)
    setup_physics(riot, args, args.dim, geo["drive_face"], geo["drive_face_index"],
                  FOAM_RADIUS)

    print_summary(args, geo)
    riot.input.generate_input(str(rin))
    print(f"[deck] wrote {rin}")


def setup_regions(riot, args, geo, bubble_file):
    ids = count()
    p0 = args.p0
    # Every region gets density + temperature (see "Ambient state" at the top)
    rho = ambient_densities(args.eos_file, p0)

    def solid(label):   # solids and foam: EOS density at (p0, T0)
        return dict(c_m_rho=rho[label], c_m_temperature=T0)

    # Pure-gas regions: cold near-vacuum, own density at T0 (below p0)
    gas = {name: gas_state(args.eos_file, rho_gas, p0, f"{name} air")
           for name, rho_gas in (("background", BACKGROUND_RHO), ("voids", VOID_RHO),
                                 ("cavity", CAVITY_RHO))}
    axial_axis = {1: 0, 2: 2, 3: 1}[args.dim]   # which Cartesian component is axial

    def region(name, matid, mask_type, **kw):
        riot.input(f"region{next(ids)}", name=name, mask_type=mask_type, matid=matid, **kw)

    def cyl(name, matid, radius, a0, a1, **state):
        ends = {}
        for c, axis in zip("xyz", range(3)):
            ends[f"{c}0"] = a0 if axis == axial_axis else 0.0
            ends[f"{c}1"] = a1 if axis == axial_axis else 0.0
        region(name, matid, "inside_cylinder", radius=radius, **ends, **state)

    def python_region(name, matid, params, **state):
        region(name, matid, "python", **state)
        riot.input(f"{name}/params", dim=args.dim, **params)

    walls = args.dim >= 2   # casing, sleeve, fillet and cavity never touch the 1-D axis

    region("air", MATID["air"], "background", **gas["background"])

    if walls:
        cyl("al_cylinder", MATID["al"], CASING_RADIUS,
            AXIAL_MIN - MARGIN, AXIAL_MAX + MARGIN, **solid("al"))
        python_region("al_fillet", MATID["al"], dict(
            casing_radius=CASING_RADIUS, fillet_r=FILLET_R,
            fillet_y_start=AXIAL_MIN + FILLET_OFFSET, y_min=AXIAL_MIN), **solid("al"))
        # Al sleeve at the drive end; foam and cavity carve out its interior
        cyl("al_liner_cylinder", MATID["al_liner"], LINER_R_OUT,
            AXIAL_MIN - MARGIN, Y_SPLIT, **solid("al_liner"))

    # Foam: SiO2 + trapped air in p0/T0 equilibrium at RHO_FOAM_TARGET bulk density
    f_foam, f_air = foam_volume_fractions(rho)
    state = {}
    for label, f in (("foam", f_foam), ("foam_air", f_air)):
        m = MATID[label]
        state.update({f"c_c_mat_volume_fraction_{m}": f,
                      f"c_m_rho_{m}": rho[label], f"c_m_temperature_{m}": T0})
    cyl("foam_cylinder", [MATID["foam"], MATID["foam_air"]], FOAM_RADIUS,
        AXIAL_MIN - MARGIN, AXIAL_MAX + MARGIN, **state)

    # Bubbles: the fixed 3-D pack (bubbles.py); 1-D / 2-D sample their cut of it
    reg = bubbles.make_pack(geo["spec"])
    bubbles.save(bubble_file, reg)
    for line in bubbles.report(reg, geo["spec"], args.dim):
        print(f"[bubbles] {line}")
    params = dict(bubble_file=str(bubble_file))
    python_region("v_shells", MATID["v"], params, **solid("v"))
    python_region("glass_shells", MATID["glass"], params, **solid("glass"))
    python_region("voids", MATID["air"], params, **gas["voids"])

    # Cavity LAST so it overrides what it overlaps; near-vacuum air like the voids.
    # NOTE: OPAC_RHO_MIN floors the absorption density, so it absorbs like air at that
    # density rather than being transparent (give it its own opac "none" material
    # for a true void).
    if walls:
        python_region("vacuum_cavity", MATID["air"], dict(
            r_in=CAVITY_R_IN, r_out=CAVITY_R_OUT, y_min=AXIAL_MIN - MARGIN, y_max=Y_SPLIT),
            **gas["cavity"])


def setup_ionization(riot, args):
    riot.input("ionization",
               root_tol=1e-6,
               fully_ionized=False,
               electron_ion_coupling=args.electron_ion_coupling,
               electron_ion_coupling_model="landau_spitzer",
               coulomb_logarithm="brysk",
               electron_thermal_conduction=args.electron_conduction,
               electron_conductivity_model="spitzer_volume_average_arithmetic",
               ion_thermal_conduction=args.ion_conduction,
               ion_conductivity_model="braginskii",
               # Conduction dt: limit the fractional T_e change per step, ignoring cells
               # colder than T_scale_floor (the 1 K default lets cold cells set dt)
               timestep_control="relative",
               fractional_change_scale=0.1,
               T_scale_floor=OPAC_TEMP_MIN,
               # Newton solve for conduction
               conduction_nonlinear_tolerance=1e-6,
               conduction_nonlinear_max_iterations=50,
               conduction_linear_forcing=True,    # adaptive linear tolerance
               conduction_print_nonlinear=True,   # turn off once convergence looks good
               plasma_viscosity=args.viscosity)
    # BiCGSTAB (multigrid preconditioned) used by each Newton step. The tolerance must be
    # relative: "residual_tolerance" alone is absolute (erg/cc) and not reachable here.
    # conduction_linear_forcing overrides relative_residual_tolerance when it is on.
    riot.input("ionization/linear_solver_params",
               relative_residual_tolerance=1.0e-8,
               absolute_residual_tolerance=1.0e-20,
               volume_weight=True,
               max_coarsenings=10000,
               precondition=True,
               max_iterations=200,
               smoother="SRJ2",
               print_per_step=False)


def setup_diffusion(riot, drive_face_index):
    bc = ["zero_flux"] * 6
    bc[drive_face_index] = "python"   # radiation enters only into the foam
    riot.input("diffusion",
               update_temperature=True,
               nr_tolerance=1.0e-4,
               nriter=30,
               local_nriter=0,
               print_per_nr_step=True,
               print_per_step=True,
               opacity_temp_min=OPAC_TEMP_MIN,
               opacity_rho_min=OPAC_RHO_MIN,
               a_radiation=7.5657e-15,
               c_light=2.998e10,
               boundary_condition=bc,
               boundary_T=[T0] * 6,            # unused on the python face
               timestep_temperature_scale=OPAC_TEMP_MIN,
               temperature_fractional_change_target=1e-1,
               timestep_min_temperature=OPAC_TEMP_MIN,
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


def setup_sn(riot, args, drive_face_index):
    riot.input("radiation_transport",
               do_jacobi=True,          # implicit; robust at large optical depth
               coupling=True,           # couples to T_e when --ionization is on
               affect_fluid=True,
               nlevel=args.sn_nlevel,
               angular_mesh="latlon",
               opac_temp_min=OPAC_TEMP_MIN,
               opac_rho_min=OPAC_RHO_MIN,
               troot_tol=1e-4,
               troot_max_iter=50)
    riot.input("radiation_transport/jacobi",
               niter_limit=1000,
               err_thr_global=1.0e-3,
               # made this change to try to improve convergence... default is 0.5
               err_step_global=0,
               dt_ratio_hyperbolic=1.0e4,
               verbose=2,
               nreduce_limit=8, reduce_factor=2, ndiverge_limit=20)
    riot.input("radiation_transport/init", initialization="thermal")   # E_r = a T0^4
    # The reflecting axis face (2-D ix1) reflects radiation by default.
    riot.input("radiation_transport/bc",
               **{f"ix{drive_face_index // 2 + 1}_bc": "drive"})
    riot.input("radiation_transport/drive", drive_source="python",
               force_upwind_flux_bc=True)
    riot.input("radiation_transport/python_bc", name="rad_bc")


def print_summary(args, geo):
    print(f"[domain] axial {AXIAL_MIN:.5g} .. {AXIAL_MAX:.5g} cm "
          f"({10 * (AXIAL_MAX - AXIAL_MIN):.4g} mm), base dx = {1e4 * DX_BASE:.3f} um, "
          f"mesh {' x '.join(str(geo['mesh'][f'nx{n}']) for n in (1, 2, 3))}")
    if args.dim == 1:
        print(f"[mesh] 1-D uniform grid: {geo['mesh']['nx1']:,} cells in "
              f"{geo['mesh']['nx1'] // geo['meshblock']['nx1']} blocks of "
              f"{geo['meshblock']['nx1']}, dx = level-{geo['uniform_level']} cell everywhere")
    print(f"[mesh] v_shell='{geo['v_shell']}': numlev {geo['numlev']}, finest cell "
          f"{1e4 * geo['dx_finest']:.4f} um, V shell "
          f"{1e4 * geo['spec'].v_shell_thickness:.4f} um "
          f"({geo['v_cells_across']:.2f} cells), regions nlev_max "
          f"{geo['regions_nlev_max']}")
    if args.dim == 3:
        print(f"[mesh] 3-D base mesh = {geo['base_cells']:,} cells before refinement; "
              f"each bubble surface refines to level {geo['finest_level']}")
    if args.dim >= 2:
        print(f"[geometry] foam 0-{FOAM_RADIUS} | cavity {CAVITY_R_IN}-{CAVITY_R_OUT} "
              f"(y <= {Y_SPLIT:.4g}) | sleeve "
              f"{LINER_R_IN}-{LINER_R_OUT} (y <= {Y_SPLIT:.4g}) | casing to "
              f"{CASING_RADIUS} | collar to {CASING_RADIUS + FILLET_R:.4g}")


# ========================================================================================
# 5. PYTHON REGION MASKS AND DRIVE BC (looked up by name from the input file)
#
# riot instantiates each class, sets self.x/y/z = 0/1/2, and copies every key of the
# matching <name>/params block onto it as an attribute (self.dim, radii, ...).
# ========================================================================================
def _axial_and_radius(obj, pos):
    """Axial coordinate and distance from the column axis for riot sample positions."""
    if obj.dim == 1:
        return pos[:, 0], np.zeros(pos.shape[0])
    if obj.dim == 3:
        return pos[:, 1], np.hypot(pos[:, 0], pos[:, 2])
    return pos[:, 2], np.hypot(pos[:, 0], pos[:, 1])


class al_fillet:
    """Collar (to the bottom face + offset) and concave fillet on the casing wall."""

    def mask(self, pos):
        y, r = _axial_and_radius(self, pos)
        rc = self.casing_radius + self.fillet_r
        yc = self.fillet_y_start + self.fillet_r
        in_r = (r >= self.casing_radius) & (r <= rc)
        collar = in_r & (y >= self.y_min) & (y <= self.fillet_y_start)
        arc = (in_r & (y > self.fillet_y_start) & (y <= yc)
               & ((r - rc) ** 2 + (y - yc) ** 2 >= self.fillet_r ** 2))
        return collar | arc


class vacuum_cavity:
    """Low-density annulus r_in <= r <= r_out, y_min <= y <= y_max."""

    def mask(self, pos):
        y, r = _axial_and_radius(self, pos)
        return ((r >= self.r_in) & (r <= self.r_out)
                & (y >= self.y_min) & (y <= self.y_max))


class _BubbleMask:
    def _points(self, pos):
        """Sample positions in the bubble frame (column axis = z)."""
        if self.dim == 1:
            pts = np.zeros_like(pos)
            pts[:, 2] = pos[:, 0]
            return pts
        if self.dim == 3:
            return pos[:, [0, 2, 1]]            # column axis y -> third coordinate
        return pos

    def _classify(self, pos, layer):
        return bubbles.classify(bubbles.load(self.bubble_file), self._points(pos), layer)


class v_shells(_BubbleMask):
    def mask(self, pos):
        return self._classify(pos, "outer")


class glass_shells(_BubbleMask):
    def mask(self, pos):
        return self._classify(pos, "inner")


class voids(_BubbleMask):
    def mask(self, pos):
        return self._classify(pos, "center")


_drive_cache = {}


def drive_temperature(t, drive_file=DRIVE_FILE, time_scale=DRIVE_TIME_SCALE,
                      temp_scale=DRIVE_TEMP_SCALE, off_time=DRIVE_OFF_TIME, t_amb=T0):
    """Drive radiation temperature (K) at time t (s); ambient after off_time."""
    key = (str(drive_file), time_scale, temp_scale, off_time, t_amb)
    if key not in _drive_cache:
        d = np.loadtxt(drive_file)
        _drive_cache[key] = (np.append(d[:, 0] * time_scale, off_time),
                             np.append(d[:, 1] * temp_scale * EV_TO_K, t_amb))
    times, temps = _drive_cache[key]
    return np.interp(t, times, temps)


class rad_bc:
    """Foam-only radiation drive on the drive face; ambient elsewhere.

    Used by both <diffusion/python_bc> and <radiation_transport/python_bc>. pos holds
    raw mesh coordinates. On the 2-D / 3-D face the drive has a hard cutoff at the foam
    radius (R = pos[:, 0] in RZ, hypot(x, z) in 3-D); the 1-D face is a single point on
    the axis.
    """

    def rad_temperature(self, t, face, pos, T):
        if face != self.drive_face:
            T[:] = self.T0
            return
        Td = drive_temperature(t, self.drive_file, self.time_scale, self.temp_scale,
                               self.off_time, self.T0)
        if self.dim == 1:
            T[:] = Td
            return
        r = np.hypot(pos[:, 0], pos[:, 2]) if self.dim == 3 else pos[:, 0]
        T[:] = np.where(r <= self.foam_radius, Td, self.T0)


# ========================================================================================
# 6. OPTIONAL DIAGNOSTIC
# ========================================================================================
def plot_drive(args, fname="output/drive_profile.png"):
    """T(t) at the drive face, and (2-D) the radial profile across it."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Path(fname).parent.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
    t = np.linspace(0.0, max(args.tlim, DRIVE_OFF_TIME), 2000)
    axs[0].plot(t * 1e9, drive_temperature(t) / EV_TO_K, lw=2)
    axs[0].axhline(T0 / EV_TO_K, color="gray", ls="--", lw=1, label=f"T0 = {T0:g} K")
    axs[0].set(xlabel="time [ns]", ylabel="drive temperature [eV]",
               title="Drive temperature vs time")

    bc = rad_bc()
    bc.__dict__.update(drive_face="inner_x2", dim=2, foam_radius=FOAM_RADIUS, T0=T0,
                       drive_file=DRIVE_FILE, time_scale=DRIVE_TIME_SCALE,
                       temp_scale=DRIVE_TEMP_SCALE, off_time=DRIVE_OFF_TIME)
    r = np.linspace(0.0, R_MAX, 1000)
    pos = np.zeros((r.size, 3))
    pos[:, 0] = r
    for tt in [0.0, 2e-9, 5e-9, 1e-8, 2e-8]:
        T = np.empty_like(r)
        bc.rad_temperature(tt, "inner_x2", pos, T)
        axs[1].plot(r * 10, T / EV_TO_K, label=f"t = {tt * 1e9:g} ns")
    axs[1].axvline(FOAM_RADIUS * 10, color="k", ls=":", lw=1, label="foam radius")
    axs[1].set(xlabel="r [mm]", ylabel="drive temperature [eV]",
               title="Radial drive profile (2-D face)")
    for ax in axs:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    print(f"[drive] wrote {fname}")


if __name__ == "__main__":
    _args = resolve_args(build_parser().parse_args())
    make_input(_args)
    if _args.plot_drive:
        plot_drive(_args)
