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
"""One radflow001 microballoon (23/25 um glass, 0.1 um V, air void) in a cube of its
SiO2 foam: does the V shell need to be geometrically resolved? 3-D Cartesian build.

Domain: exactly ONE base meshblock of radflow001 (16^3 cells of 6.641 um = 106.25 um
cube), with the bubble centred in it (on the cube centre, which is a cell corner at every
level). The bubble is 0.68% of the volume. --level is the mesh numlevel, identical to
radflow001's, so every level has the same cell size and block size as the full deck.

  L   dx (um)  cells across V  default sub    cells
  5    0.415       0.24            6          7e5     smeared (production)
  6    0.208       0.48            5          2e6
  7    0.104       0.96            4          9e6
  8    0.052       1.9             3          6e7     resolved (~2 cells)
  9    0.026       3.9             2          2e8     resolved (radflow001 "resolved")

Sub-cell mixing (--sub = regions/nlev_max) is on by default, set to 11 - L, which gives
about 15 samples across the V at every level. --sub 0 turns it off.

Runs (add --rad sn or --rad diffusion; first do each with the default --rad none to check
that the V/glass/void volumes match the exact ones printed):
  --level 9 --sub 2    reference: V resolved, ~4 cells across
  --level 8 --sub 3    V just resolved, ~2 cells
  --level 7 --sub 4    ~1 cell across V
  --level 6 --sub 5    smeared
  --level 5 --sub 6    smeared, production setting
  --level 5 --sub 0    production with no sub-cell mixing, to show what mixing buys
If L 5 sub 6 matches L 9, smearing the V is fine. Otherwise the coarsest level that
matches L 9 is the one you need.
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np

DECK_DIR = Path(__file__).resolve().parent
if str(DECK_DIR) not in sys.path:
    sys.path.insert(0, str(DECK_DIR))

import bubbles                      # noqa: E402
import radflow001 as deck           # noqa: E402  (constants, materials, physics setup)
from random_spherical_regions import SphericalRegions   # noqa: E402

# ========================================================================================
# 1. GEOMETRY
# ========================================================================================
UM = 1.0e-4
NX_BOX = deck.NX_BLOCK                           # one radflow001 base block: 16 cells
DX_BASE = deck.DX_BASE                           # radflow001 base cell, 6.641 um
BOX = NX_BOX * DX_BASE                           # 106.25 um
HALF = 0.5 * BOX
CENTER = np.zeros(3)                             # bubble at the cube centre
SPEC = bubbles.bubble_spec(True, 1.0, foam_radius=1.0, z_min=-1.0, z_max=1.0,
                           volume_fraction=0.025)          # radii only
R_CORE, R_MID, R_OUT = SPEC.r_core, SPEC.r_middle, SPEC.r_outer[1]
V_THICK = R_OUT - R_MID
GLASS_THICK = R_MID - R_CORE


def dx_at(level):
    """Cell size at radflow001 refinement level `level` (1 = its base)."""
    return deck.DX_BASE / 2 ** (level - 1)


def default_sub(level, samples=8):
    """Smallest sub-cell depth giving at least `samples` sub-cells across the V shell."""
    return max(0, math.ceil(math.log2(samples * dx_at(level) / V_THICK) - 1e-9))


# ========================================================================================
# 2. ARGUMENTS
# ========================================================================================
def build_parser():
    p = argparse.ArgumentParser(
        description="Single-microballoon resolution test (see the module docstring).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    on_off = argparse.BooleanOptionalAction

    g = p.add_argument_group("resolution")
    g.add_argument("--level", type=int, required=True,
                   help="Mesh numlevel, as in radflow001: 5 = production (smeared "
                        "V), 9 = resolved V")
    g.add_argument("--sub", type=int, default=None,
                   help="Sub-cell depth (regions nlev_max); default = smallest giving "
                        ">= 8 samples across the V shell")

    g = p.add_argument_group("physics (same options as radflow001)")
    g.add_argument("--rad", choices=["none", "diffusion", "sn"], default="none",
                   help="none = initial state only; diffusion / sn = radflow001's drive "
                        "on the inner_x2 (y) face")
    g.add_argument("--tlim", type=float, default=1e-9, help="End time (s), with --rad")
    g.add_argument("--sn_nlevel", type=int, default=2)
    g.add_argument("--p0", type=float, default=deck.P0)
    g.add_argument("--ionization", action=on_off, default=True)
    g.add_argument("--electron_ion_coupling", action=on_off, default=True)
    g.add_argument("--electron_conduction", action=on_off, default=False)
    g.add_argument("--ion_conduction", action=on_off, default=False)
    g.add_argument("--viscosity", action=on_off, default=False)
    g.add_argument("--analytic_electrons", action=on_off, default=False)

    g = p.add_argument_group("files")
    g.add_argument("--eos_file", default=deck.DEFAULT_EOS_FILE)
    g.add_argument("--opac_file", default=deck.DEFAULT_OPAC_FILE)
    g.add_argument("--rin", default=None,
                   help="Input file to write (default: single_bubble_L<level>_s<sub>.rin)")
    return p


def resolve_args(args):
    if args.level < 1:
        raise SystemExit("--level must be >= 1")
    if args.sub is None:
        args.sub = default_sub(args.level)
    if not args.ionization:
        needs = [n for n in ("electron_conduction", "ion_conduction", "viscosity",
                             "analytic_electrons") if getattr(args, n)]
        if needs:
            raise SystemExit(f"{needs} require --ionization")
    args.tag = f"L{args.level}_s{args.sub}"
    args.eos_file = str(Path(args.eos_file).expanduser().resolve())
    args.opac_file = str(Path(args.opac_file).expanduser().resolve())
    args.rin = str(Path(args.rin).resolve() if args.rin
                   else DECK_DIR / f"single_bubble_{args.tag}.rin")
    return args


# ========================================================================================
# 3. DECK CONSTRUCTION
# ========================================================================================
def make_input(args):
    import riot

    numlevel = args.level
    dx = dx_at(args.level)
    print(f"[mesh] cube {BOX / UM:.2f} um = one {NX_BOX}^3 block of {DX_BASE / UM:.3f} um "
          f"cells; numlevel {numlevel}, finest dx {dx / UM:.4f} um; bubble at the centre")
    print(f"[mesh] cells across V {V_THICK / dx:.2f}, glass {GLASS_THICK / dx:.2f}; "
          f"sub {args.sub} -> {V_THICK / (dx / 2 ** args.sub):.1f} samples across V; "
          f"V {'resolved' if V_THICK / dx >= 2 else 'unresolved (smeared)'}")

    riot.input("riot", problem="region_pgen", verbose=False)
    riot.input("parthenon/job", problem_id=f"output/single_bubble_{args.tag}")
    if args.rad == "none":
        # One tiny step: the output is the initial state
        riot.input("parthenon/time", nlim=1, tlim=1.0, integrator="rk2", ncycle_out=1,
                   dt_init=1e-20)
        riot.input("parthenon/output1", variables=deck.output_variables(args),
                   file_type="hdf5", dt=1.0)
    else:
        riot.input("parthenon/time", nlim=-1, tlim=args.tlim, integrator="rk2",
                   ncycle_out=deck.NCYCLE_OUT, dt_init=deck.DT_INIT)
        riot.input("parthenon/output1", variables=deck.output_variables(args),
                   file_type="hdf5", dt=args.tlim / 50)

    mesh = dict(nghost=deck.NGHOST, numlevel=numlevel,
                refinement="adaptive" if numlevel > 1 else "none")
    for n in (1, 2, 3):
        mesh.update({f"nx{n}": NX_BOX, f"x{n}min": -HALF, f"x{n}max": HALF,
                     f"ix{n}_bc": "outflow", f"ox{n}_bc": "outflow"})
    if deck.uses_multigrid(args):
        mesh["multigrid"] = True
    riot.input("parthenon/mesh", **mesh)
    riot.input("parthenon/meshblock", nx1=deck.NX_BLOCK, nx2=deck.NX_BLOCK,
               nx3=deck.NX_BLOCK)
    riot.input("regions", nlev_min=0, nlev_max=args.sub)

    # radflow001's materials and refinement levels, unchanged (V / glass to the finest)
    deck.setup_materials(riot, args)

    # Regions: foam everywhere, then V shell, glass shell, void. Density + temperature
    # everywhere, as in radflow001 (see its "Ambient state" note).
    p0 = args.p0
    rho = deck.ambient_densities(args.eos_file, p0)
    # void: cold near-vacuum, own density at T0 (below p0)
    gas = deck.gas_state(args.eos_file, deck.VOID_RHO, p0, "void air")
    f_foam, f_air = deck.foam_volume_fractions(rho)
    foam, foam_air = deck.MATID["foam"], deck.MATID["foam_air"]
    riot.input("region0", name="foam", mask_type="background", matid=[foam, foam_air],
               **{f"c_c_mat_volume_fraction_{foam}": f_foam,
                  f"c_c_mat_volume_fraction_{foam_air}": f_air,
                  f"c_m_rho_{foam}": rho["foam"], f"c_m_temperature_{foam}": deck.T0,
                  f"c_m_rho_{foam_air}": rho["foam_air"],
                  f"c_m_temperature_{foam_air}": deck.T0})
    bubble = dict(cx=float(CENTER[0]), cy=float(CENTER[1]), cz=float(CENTER[2]), r_core=R_CORE, r_middle=R_MID, r_outer=R_OUT)
    for i, (name, mat) in enumerate((("bubble_v", "v"), ("bubble_glass", "glass"),
                                     ("bubble_void", "air")), start=1):
        state = gas if mat == "air" else dict(c_m_rho=rho[mat], c_m_temperature=deck.T0)
        riot.input(f"region{i}", name=name, mask_type="python",
                   matid=deck.MATID[mat], **state)
        riot.input(f"{name}/params", **bubble)

    # radflow001's physics; the whole inner_x2 face is driven
    deck.setup_physics(riot, args, 3, "inner_x2", 2, drive_radius=1.0)

    print_exact_volumes(f_foam, f_air)
    riot.input.generate_input(args.rin)
    print(f"[deck] wrote {args.rin}")


def print_exact_volumes(f_foam, f_air):
    v = {"void": R_CORE ** 3, "glass": R_MID ** 3 - R_CORE ** 3, "v": R_OUT ** 3 - R_MID ** 3}
    v = {k: 4.0 / 3.0 * np.pi * x for k, x in v.items()}
    box = BOX ** 3
    v["foam (SiO2 + air)"] = box - 4.0 / 3.0 * np.pi * R_OUT ** 3
    print(f"[exact] cube {box / UM ** 3:.6e} um^3; material volumes (um^3, fraction of "
          f"cube) to compare with sum(volume_fraction x cell volume):")
    for k, x in v.items():
        print(f"[exact]   {k:18s} {x / UM ** 3:14.6e}   {x / box:.6e}")
    print(f"[exact]   foam split: SiO2 {f_foam:.6f}, trapped air {f_air:.6f} of the foam")


# ========================================================================================
# 4. PYTHON REGION MASKS (one bubble; same classification as radflow001's masks)
# ========================================================================================
class _OneBubble:
    def _classify(self, pos, layer):
        reg = SphericalRegions(centers=np.array([[self.cx, self.cy, self.cz]]),
                               core_radii=np.array([self.r_core]),
                               outer_radii=np.array([self.r_outer]),
                               middle_radii=np.array([self.r_middle]))
        return bubbles.classify(reg, pos, layer)


class bubble_v(_OneBubble):
    def mask(self, pos):
        return self._classify(pos, "outer")


class bubble_glass(_OneBubble):
    def mask(self, pos):
        return self._classify(pos, "inner")


class bubble_void(_OneBubble):
    def mask(self, pos):
        return self._classify(pos, "center")


if __name__ == "__main__":
    make_input(resolve_args(build_parser().parse_args()))
