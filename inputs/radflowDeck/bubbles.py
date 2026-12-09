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
"""Microballoon (V-coated glass bubble) set for the radflow deck.

Pure numpy. Used at input-generation time to place the bubbles, and at riot run time
(through load()) by the region masks in radflow001.py.

What it does:
    1. builds ONE fixed 3-D sphere pack (fixed seed, so it is identical every run and
       in every dimension) whose sphere volume fraction is trimmed to the requested
       loading, and reports the loading the solver will see;
    2. saves it next to the .rin file (save) so riot reads back exactly the same set at
       run time (load);
    3. classifies mesh sample points as V shell / glass shell / void (classify), testing
       only the bubbles near the points -- essential in 3-D, where there are thousands.

Every dimension uses the same pack:
    3-D   the whole pack is on the mesh (loading = the requested value)
    2-D   RZ samples the pack's y = 0, R > 0 half-plane; each cut circle is revolved
    1-D   the column centerline; each pierced sphere appears as its chord
The 1-D / 2-D cuts are exact cross-sections of the 3-D problem, so the loading they see
differs from the 3-D value (reported at generation time).

The pack lives in the frame of ``generate_regions_in_cylinder``: column axis z, centers
(x, y, z). The masks map the mesh sample positions into it:

    3-D Cartesian   pos = (x, y, z), column axis y  ->  (x, z, y)
    2-D RZ          pos = (R, 0, Z)  ->  used as is
    1-D Cartesian   pos = (a, 0, 0)  ->  (0, 0, a)
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from random_spherical_regions import SphericalRegions, generate_regions_in_cylinder

SEED = 1215    # fixed: the pack is the same every run


@dataclass(frozen=True)
class BubbleSpec:
    """Everything needed to realize the bubble set."""

    r_core: float                      # air void radius
    r_middle: float                    # glass / V interface
    r_outer: tuple                     # (min, max) outer radius, sampled uniformly
    foam_radius: float                 # containing column
    z_min: float                       # full column extent
    z_max: float
    volume_fraction: float             # requested 3-D loading of the foam column
    seed: int = SEED

    @property
    def v_shell_thickness(self):
        return max(self.r_outer) - self.r_middle

    @property
    def column_volume(self):
        return np.pi * self.foam_radius**2 * (self.z_max - self.z_min)

    @property
    def mean_sphere_volume(self):
        """Radii are uniform on [r_min, r_max], so use E[r^3]."""
        a, b = self.r_outer
        er3 = a**3 if b == a else (b**4 - a**4) / (4.0 * (b - a))
        return 4.0 / 3.0 * np.pi * er3


def bubble_spec(production, scale_factor, **kwargs):
    """Radii for the real microballoons, or for scaled comparable-shell bubbles."""
    um = 1.0e-4
    if production:
        # Real V-coated silica microballoons: 23/25 um ID/OD, 0.1 um V coating
        r_outer = 0.5 * 25.0 * um
        return BubbleSpec(r_core=0.5 * 23.0 * um, r_middle=r_outer - 0.1 * um,
                          r_outer=(r_outer, r_outer), **kwargs)
    # Glass and vanadium thicknesses comparable
    s = scale_factor * 0.5
    return BubbleSpec(r_core=s * 1.56e-2, r_middle=s * 1.96e-2,
                      r_outer=(s * 2.30e-2, s * 2.50e-2), **kwargs)


def _subset(reg, sel):
    return SphericalRegions(
        centers=reg.centers[sel], core_radii=reg.core_radii[sel],
        outer_radii=reg.outer_radii[sel],
        middle_radii=None if reg.middle_radii is None else reg.middle_radii[sel])


def make_pack(spec):
    """The 3-D pack whose sphere volume fraction is closest to the target.

    A few percent more spheres than expected are drawn (uniform by volume, whole sphere
    inside the column, no overlaps), then the list is trimmed to the prefix whose summed
    volume lands closest to volume_fraction * column volume. The draws are sequential,
    so the prefix is itself a uniform, non-overlapping pack.
    """
    f = spec.volume_fraction
    n_expected = f * spec.column_volume / spec.mean_sphere_volume
    reg = generate_regions_in_cylinder(
        count=max(2, int(np.ceil(1.05 * n_expected)) + 2), z_min=spec.z_min,
        z_max=spec.z_max, cylinder_radius=spec.foam_radius, core_radius=spec.r_core,
        middle_radius=spec.r_middle, outer_radius=spec.r_outer, dimension=3,
        non_overlapping=True, seed=spec.seed)
    cum = np.cumsum(4.0 / 3.0 * np.pi * reg.outer_radii**3) / spec.column_volume
    k = max(1, int(np.searchsorted(cum, f)))
    if k < cum.size and abs(cum[k] - f) < abs(cum[k - 1] - f):
        k += 1
    return _subset(reg, np.arange(k))


def report(reg, spec, dim):
    """Summary lines: the 3-D loading, and what the 1-D / 2-D cut actually sees."""
    c, r = reg.centers, reg.outer_radii
    vf3 = (4.0 / 3.0 * np.pi * r**3).sum() / spec.column_volume
    inside = bool((np.hypot(c[:, 0], c[:, 1]) + r <= spec.foam_radius * (1 + 1e-12)).all()
                  and (c[:, 2] - r >= spec.z_min).all() and (c[:, 2] + r <= spec.z_max).all())
    lines = [f"3-D pack: {r.size} spheres (seed {spec.seed}), sphere volume fraction "
             f"{vf3:.4f} (target {spec.volume_fraction:.4f}), all inside the column: "
             f"{inside}"]
    if dim == 2:
        x, h = c[:, 0], c[:, 1]
        cut = (np.abs(h) < r) & (x > 0.0)
        a2 = r[cut]**2 - h[cut]**2
        ring = (np.pi * a2 * 2.0 * np.pi * x[cut]).sum() / spec.column_volume
        lines.append(f"2-D RZ cut: {int(cut.sum())} circles; revolved volume fraction the "
                     f"solver sees = {ring:.4f}")
    elif dim == 1:
        d2 = c[:, 0]**2 + c[:, 1]**2
        hit = d2 < r**2
        frac = (2.0 * np.sqrt(r[hit]**2 - d2[hit])).sum() / (spec.z_max - spec.z_min)
        lines.append(f"1-D centerline: {int(hit.sum())} spheres pierced; line fraction "
                     f"the solver sees = {frac:.4f}")
    else:
        lines.append("3-D: the whole pack is on the mesh")
    return lines


# ----------------------------------------------------------------------------------------
# Persistence: the set is written next to the .rin file and read back by the masks at
# run time.
# ----------------------------------------------------------------------------------------
def save(path, reg):
    np.savez(path, centers=reg.centers, core_radii=reg.core_radii,
             outer_radii=reg.outer_radii,
             middle_radii=(reg.middle_radii if reg.middle_radii is not None
                           else np.empty(0)))


_cache = {}


def load(path):
    path = str(Path(path).resolve())
    if path not in _cache:
        d = np.load(path)
        mid = d["middle_radii"]
        _cache[path] = SphericalRegions(
            centers=d["centers"], core_radii=d["core_radii"],
            outer_radii=d["outer_radii"], middle_radii=mid if mid.size else None)
    return _cache[path]


def classify(reg, points, layer):
    """1 where points lie in `layer` ("outer" = V shell, "inner" = glass shell,
    "center" = void) of any bubble, else 0.

    Only bubbles whose bounding box overlaps the points' bounding box are tested; riot
    calls the masks one block (or sub-cell batch) at a time, so this is a handful of
    bubbles instead of thousands. Same answer as testing all of them.
    """
    points = np.asarray(points, dtype=float)
    out = np.zeros(points.shape[0], dtype=np.uint8)
    if points.shape[0] == 0 or reg.outer_radii.size == 0:
        return out
    lo, hi = points.min(axis=0), points.max(axis=0)
    rr = reg.outer_radii[:, None]
    near = np.flatnonzero(np.all((reg.centers + rr >= lo) & (reg.centers - rr <= hi),
                                 axis=1))
    if near.size == 0:
        return out
    sub = _subset(reg, near)
    return {"outer": sub.classify_outer_shell_points,
            "inner": sub.classify_inner_shell_points,
            "center": sub.classify_center_points}[layer](points)
