#!/usr/bin/env python3
"""Generate random spherical regions and classify points against them."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class SphericalRegions:
    """Spherical centers surrounded by optional inner and outer shells."""

    centers: NDArray[np.float64]       # shape: (number_of_regions, dimension)
    core_radii: NDArray[np.float64]    # shape: (number_of_regions,)
    outer_radii: NDArray[np.float64]   # shape: (number_of_regions,)
    middle_radii: NDArray[np.float64] | None = None

    def classify_center_points(self, points: ArrayLike) -> NDArray[np.uint8]:
        """Return 1 for points in any central region and 0 otherwise."""

        return classify_center_points(points, self)

    def classify_shell_points(self, points: ArrayLike) -> NDArray[np.uint8]:
        """Return 1 for points in either shell, excluding the centers."""

        return classify_shell_points(points, self)

    def classify_inner_shell_points(
        self, points: ArrayLike
    ) -> NDArray[np.uint8]:
        """Return 1 for points in an inner shell and 0 otherwise."""

        return classify_inner_shell_points(points, self)

    def classify_outer_shell_points(
        self, points: ArrayLike
    ) -> NDArray[np.uint8]:
        """Return 1 for points in an outer shell and 0 otherwise."""

        return classify_outer_shell_points(points, self)

    def classify_inside_points(self, points: ArrayLike) -> NDArray[np.uint8]:
        """Return 1 for points in either a center or shell and 0 otherwise."""

        return classify_inside_points(points, self)

    def classify_outside_points(self, points: ArrayLike) -> NDArray[np.uint8]:
        """Return 1 for points outside every region and 0 otherwise."""

        return classify_outside_points(points, self)


def generate_regions(
    count: int,
    bounds: ArrayLike,
    core_radius: float,
    outer_radius: float | tuple[float, float],
    *,
    middle_radius: float | None = None,
    seed: int = 1250,
    non_overlapping: bool = True,
    keep_inside_bounds: bool = True,
    max_attempts_per_region: int = 100_000,
) -> SphericalRegions:
    """Generate randomly positioned spherical cores and shells.

    Parameters
    ----------
    count:
        Number of regions to generate.
    bounds:
        ``[(xmin, xmax), (ymin, ymax), ...]``. Three entries give 3-D regions.
    core_radius:
        Radius of every central region.
    outer_radius:
        Either one outer radius or ``(minimum, maximum)`` for random radii.
    middle_radius:
        Boundary between the inner and outer shells. If omitted, there is one
        shell extending from ``core_radius`` to ``outer_radius``.
    seed:
        Random seed, making the result reproducible.
    non_overlapping:
        If true, outer spheres may not overlap.
    keep_inside_bounds:
        If true, complete outer spheres must lie within ``bounds``.
    """

    bounds_array = np.asarray(bounds, dtype=float)
    if bounds_array.ndim != 2 or bounds_array.shape[1] != 2:
        raise ValueError("bounds must have shape (dimension, 2)")
    if count < 0:
        raise ValueError("count must be nonnegative")
    if core_radius < 0.0:
        raise ValueError("core_radius must be nonnegative")

    if np.isscalar(outer_radius):
        outer_min = outer_max = float(outer_radius)
    else:
        outer_min, outer_max = map(float, outer_radius)

    effective_middle_radius = (
        core_radius if middle_radius is None else float(middle_radius)
    )
    if not core_radius <= effective_middle_radius <= outer_min <= outer_max:
        raise ValueError(
            "radii must satisfy core_radius <= middle_radius <= "
            "outer minimum <= outer maximum"
        )
    if np.any(bounds_array[:, 1] <= bounds_array[:, 0]):
        raise ValueError("every upper bound must exceed its lower bound")

    rng = np.random.default_rng(seed)
    centers: list[NDArray[np.float64]] = []
    outer_radii: list[float] = []

    for region_number in range(count):
        for _ in range(max_attempts_per_region):
            radius = rng.uniform(outer_min, outer_max)

            lower = bounds_array[:, 0].copy()
            upper = bounds_array[:, 1].copy()
            if keep_inside_bounds:
                lower += radius
                upper -= radius
            if np.any(upper < lower):
                raise ValueError("an outer sphere cannot fit inside the bounds")

            center = rng.uniform(lower, upper)

            if non_overlapping and centers:
                existing_centers = np.asarray(centers)
                separations_squared = np.sum(
                    (existing_centers - center) ** 2, axis=1
                )
                required_separations = np.asarray(outer_radii) + radius
                if np.any(separations_squared < required_separations**2):
                    continue

            centers.append(center)
            outer_radii.append(radius)
            break
        else:
            raise RuntimeError(
                f"Could not place region {region_number} after "
                f"{max_attempts_per_region} attempts; reduce the count or radii."
            )

    dimension = bounds_array.shape[0]
    centers_array = np.asarray(centers, dtype=float).reshape(count, dimension)
    return SphericalRegions(
        centers=centers_array,
        core_radii=np.full(count, core_radius, dtype=float),
        outer_radii=np.asarray(outer_radii, dtype=float),
        middle_radii=(
            None
            if middle_radius is None
            else np.full(count, effective_middle_radius, dtype=float)
        ),
    )


def generate_regions_in_cylinder(
    count: int,
    z_min: float,
    z_max: float,
    cylinder_radius: float,
    core_radius: float,
    outer_radius: float | tuple[float, float],
    *,
    middle_radius: float | None = None,
    dimension: int = 3,
    cylinder_center: tuple[float, float] = (0.0, 0.0),
    sphere_center_y: float | None = None,
    seed: int = 1250,
    non_overlapping: bool = True,
    keep_inside_cylinder: bool = True,
    max_attempts_per_region: int = 100_000,
) -> SphericalRegions:
    """Generate 3-D spherical regions inside a z-aligned cylinder.

    Centers are sampled uniformly by volume. When ``keep_inside_cylinder`` is
    true, each complete outer sphere is kept inside both the curved cylinder
    wall and the two endcaps.

    Parameters
    ----------
    count:
        Number of spherical regions.
    z_min, z_max:
        Axial limits of the cylinder.
    cylinder_radius:
        Radius of the containing cylinder.
    core_radius:
        Radius of every central region.
    outer_radius:
        One outer radius or ``(minimum, maximum)`` for random outer radii.
    middle_radius:
        Boundary between the inner and outer shells. If omitted, there is one
        shell extending from ``core_radius`` to ``outer_radius``.
    dimension:
        Spatial dimension of the calculation. In 3-D, centers fill the
        cylindrical volume. In 2-D, centers lie in a constant-y x-z plane.
        Centers and query points still use three coordinates in both cases.
    cylinder_center:
        ``(x, y)`` position of the cylinder axis.
    sphere_center_y:
        Constant y coordinate used in 2-D. It defaults to the y coordinate of
        ``cylinder_center``. Supplying this option also selects 2-D behavior
        for backward compatibility.
    seed:
        Random seed, making the placement reproducible.
    non_overlapping:
        If true, outer spheres may not overlap.
    keep_inside_cylinder:
        If true, complete spheres rather than only their centers must lie
        inside the cylinder.
    """

    if count < 0:
        raise ValueError("count must be nonnegative")
    if dimension not in (2, 3):
        raise ValueError("dimension must be either 2 or 3")
    if z_max <= z_min:
        raise ValueError("z_max must be greater than z_min")
    if cylinder_radius <= 0.0:
        raise ValueError("cylinder_radius must be positive")
    if core_radius < 0.0:
        raise ValueError("core_radius must be nonnegative")

    if np.isscalar(outer_radius):
        outer_min = outer_max = float(outer_radius)
    else:
        outer_min, outer_max = map(float, outer_radius)

    effective_middle_radius = (
        core_radius if middle_radius is None else float(middle_radius)
    )
    if not core_radius <= effective_middle_radius <= outer_min <= outer_max:
        raise ValueError(
            "radii must satisfy core_radius <= middle_radius <= "
            "outer minimum <= outer maximum; "
            f"received core_radius={core_radius}, "
            f"middle_radius={effective_middle_radius}, "
            f"outer_radius=({outer_min}, {outer_max})"
        )

    x_axis, y_axis = map(float, cylinder_center)
    use_embedded_plane = dimension == 2 or sphere_center_y is not None
    plane_y = y_axis if sphere_center_y is None else float(sphere_center_y)
    rng = np.random.default_rng(seed)
    centers: list[NDArray[np.float64]] = []
    outer_radii: list[float] = []

    for region_number in range(count):
        for _ in range(max_attempts_per_region):
            radius = rng.uniform(outer_min, outer_max)
            margin = radius if keep_inside_cylinder else 0.0
            available_radial_distance = cylinder_radius - margin
            lower_z = z_min + margin
            upper_z = z_max - margin

            if available_radial_distance < 0.0 or upper_z < lower_z:
                raise ValueError(
                    "an outer sphere cannot fit inside the specified cylinder"
                )

            if not use_embedded_plane:
                # sqrt(U) produces a uniform distribution over circular area.
                radial_distance = (
                    available_radial_distance * np.sqrt(rng.random())
                )
                angle = rng.uniform(0.0, 2.0 * np.pi)
                x = x_axis + radial_distance * np.cos(angle)
                y = y_axis + radial_distance * np.sin(angle)
            else:
                y = plane_y
                y_offset = y - y_axis
                if abs(y_offset) > available_radial_distance:
                    raise ValueError(
                        "the requested sphere-center plane leaves no room "
                        "for an outer sphere inside the cylinder"
                    )
                x_half_width = np.sqrt(
                    available_radial_distance**2 - y_offset**2
                )
                x = rng.uniform(x_axis - x_half_width, x_axis + x_half_width)

            center = np.array([x, y, rng.uniform(lower_z, upper_z)])

            if non_overlapping and centers:
                existing_centers = np.asarray(centers)
                separations_squared = np.sum(
                    (existing_centers - center) ** 2, axis=1
                )
                required_separations = np.asarray(outer_radii) + radius
                if np.any(separations_squared < required_separations**2):
                    continue

            centers.append(center)
            outer_radii.append(radius)
            break
        else:
            raise RuntimeError(
                f"Could not place region {region_number} after "
                f"{max_attempts_per_region} attempts; reduce the count or radii."
            )

    centers_array = np.asarray(centers, dtype=float).reshape(count, 3)
    return SphericalRegions(
        centers=centers_array,
        core_radii=np.full(count, core_radius, dtype=float),
        outer_radii=np.asarray(outer_radii, dtype=float),
        middle_radii=(
            None
            if middle_radius is None
            else np.full(count, effective_middle_radius, dtype=float)
        ),
    )


def classify_points(
    points: ArrayLike,
    regions: SphericalRegions,
) -> tuple[NDArray[np.str_], NDArray[np.int64]]:
    """Classify every point by its innermost containing radial layer.

    Returns
    -------
    labels:
        One string per point. With two shells the possibilities are
        ``"center"``, ``"inner_shell"``, ``"outer_shell"``, and
        ``"outside"``. With one shell, ``"shell"`` is used.
    region_indices:
        Index of the containing spherical region, or ``-1`` when outside.

    Points on the core boundary count as ``center``; points on the outer
    boundary count as ``shell``. If regions overlap, their cores and outer
    spheres are combined by union: a core always takes precedence over a
    shell. ``region_indices`` contains the first matching region in that case.
    """

    points_array = np.asarray(points, dtype=float)
    if points_array.ndim == 1:
        points_array = points_array[np.newaxis, :]
    if points_array.ndim != 2:
        raise ValueError("points must have shape (number_of_points, dimension)")
    if regions.centers.ndim != 2:
        raise ValueError("region centers must be a two-dimensional array")
    if points_array.shape[1] != regions.centers.shape[1]:
        raise ValueError("points and region centers have different dimensions")

    point_count = points_array.shape[0]
    labels = np.full(point_count, "outside", dtype="<U11")
    region_indices = np.full(point_count, -1, dtype=np.int64)
    inside_any_core = np.zeros(point_count, dtype=bool)
    inside_any_middle_sphere = np.zeros(point_count, dtype=bool)
    inside_any_outer_sphere = np.zeros(point_count, dtype=bool)

    if regions.middle_radii is None:
        middle_radii = regions.core_radii
        has_two_shells = False
    else:
        middle_radii = regions.middle_radii
        has_two_shells = True

    # Looping over regions avoids allocating an N_points x N_regions distance
    # matrix, which can be enormous for a fine computational mesh.
    for index, (center, core_radius, middle_radius, outer_radius) in enumerate(
        zip(
            regions.centers,
            regions.core_radii,
            middle_radii,
            regions.outer_radii,
        )
    ):
        distance_squared = np.sum((points_array - center) ** 2, axis=1)
        in_outer_sphere = distance_squared <= outer_radius**2
        in_middle_sphere = distance_squared <= middle_radius**2
        in_core = distance_squared <= core_radius**2

        first_match = in_outer_sphere & (region_indices < 0)
        region_indices[first_match] = index
        inside_any_outer_sphere |= in_outer_sphere
        inside_any_middle_sphere |= in_middle_sphere
        inside_any_core |= in_core

    # Form the union only after examining every sphere. This ensures that a
    # point in one core cannot be overwritten as "shell" by another sphere.
    labels[inside_any_outer_sphere] = (
        "outer_shell" if has_two_shells else "shell"
    )
    if has_two_shells:
        labels[inside_any_middle_sphere] = "inner_shell"
    labels[inside_any_core] = "center"

    return labels, region_indices


def classify_center_points(
    points: ArrayLike,
    regions: SphericalRegions,
) -> NDArray[np.uint8]:
    """Return a binary mask selecting points in any central region."""

    labels, _ = classify_points(points, regions)
    return (labels == "center").astype(np.uint8)


def classify_shell_points(
    points: ArrayLike,
    regions: SphericalRegions,
) -> NDArray[np.uint8]:
    """Return a binary mask selecting shell points, excluding the centers."""

    labels, _ = classify_points(points, regions)
    return np.isin(labels, ("shell", "inner_shell", "outer_shell")).astype(
        np.uint8
    )


def classify_inner_shell_points(
    points: ArrayLike,
    regions: SphericalRegions,
) -> NDArray[np.uint8]:
    """Return a binary mask selecting only the inner shell."""

    labels, _ = classify_points(points, regions)
    return (labels == "inner_shell").astype(np.uint8)


def classify_outer_shell_points(
    points: ArrayLike,
    regions: SphericalRegions,
) -> NDArray[np.uint8]:
    """Return a binary mask selecting only the outer shell."""

    labels, _ = classify_points(points, regions)
    return np.isin(labels, ("shell", "outer_shell")).astype(np.uint8)


def classify_inside_points(
    points: ArrayLike,
    regions: SphericalRegions,
) -> NDArray[np.uint8]:
    """Return a binary mask selecting points in a center or shell."""

    _, region_indices = classify_points(points, regions)
    return (region_indices >= 0).astype(np.uint8)


def classify_outside_points(
    points: ArrayLike,
    regions: SphericalRegions,
) -> NDArray[np.uint8]:
    """Return a binary mask selecting points outside every region."""

    _, region_indices = classify_points(points, regions)
    return (region_indices < 0).astype(np.uint8)


if __name__ == "__main__":
    regions = generate_regions_in_cylinder(
        count=10,
        z_min=-0.085,
        z_max=0.085,
        cylinder_radius=0.046,
        core_radius=0.5 * 1.56e-2,
        middle_radius=0.5 * 1.96e-2,
        outer_radius=(0.5 * 2.30e-2, 0.5 * 2.50e-2),
        dimension=2,
        seed=1250,
    )

    points = np.array(
        [
            regions.centers[0],
            regions.centers[0] + [1.0e-3, 0.0, 0.0],
            [1.0, 1.0, 1.0],
        ]
    )
    labels, containing_regions = classify_points(points, regions)

    print("inner-shell mask:", regions.classify_inner_shell_points(points))
    print("outer-shell mask:", regions.classify_outer_shell_points(points))
    print("center mask:", regions.classify_center_points(points))

    for point, label, region in zip(points, labels, containing_regions):
        print(f"{point}: {label}, region index {region}")

