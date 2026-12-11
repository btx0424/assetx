from __future__ import annotations

from dataclasses import dataclass, replace

import mujoco
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation as sRot

from assetx.core.asset import (
    EditableApprox,
    MujocoAsset,
    append_editable_approx,
)
from assetx.core.transforms._geom import (
    compile_asset_spec,
    geom_hull_points_world,
    geom_points_world,
    points_in_body_frame,
)
from assetx.core.transforms.base import Transform
from assetx.core.transforms.edit import _name_matches


class ReplaceCylinderWithCapsule(Transform):
    """Turn cylinder geoms into capsules of the same size and axis.

    ``include`` and ``exclude`` are full-match regexes. A pattern hits when
    either the geom name or the parent body name matches. An empty name does
    not match, so an unnamed geom is selected only through its body, or when
    ``include`` is omitted. A cylinder is converted when it matches ``include``
    (or ``include`` is omitted) and does not match ``exclude``. The default
    converts every cylinder.

    Example
    -------
    ::

        ReplaceCylinderWithCapsule(exclude=[".*_wheel"])
    """

    def __init__(
        self,
        *,
        include: list[str] | None = None,
        exclude: list[str] | None = None,
    ) -> None:
        self.include = list(include) if include is not None else None
        self.exclude = list(exclude) if exclude is not None else None

    def _selected(self, geom: mujoco.MjsGeom) -> bool:
        names = [geom.name or ""]
        parent = geom.parent
        if parent is not None and parent.name:
            names.append(parent.name)
        if self.include is not None and not any(
            _name_matches(name, self.include) for name in names
        ):
            return False
        if self.exclude is not None and any(
            _name_matches(name, self.exclude) for name in names
        ):
            return False
        return True

    def transform(self, asset: MujocoAsset) -> MujocoAsset:
        spec = asset.spec.copy()
        for geom in spec.geoms:
            if geom.type == mujoco.mjtGeom.mjGEOM_CYLINDER and self._selected(geom):
                geom.type = mujoco.mjtGeom.mjGEOM_CAPSULE
        return replace(asset, spec=spec)


@dataclass(frozen=True)
class AABBFit:
    """Axis-aligned box pose/size in a host body frame (MuJoCo conventions)."""

    pos: tuple[float, float, float]
    half_sizes: tuple[float, float, float]  # MuJoCo box size (half-extents)


@dataclass(frozen=True)
class CapsuleFit:
    """Capsule pose/size in a host body frame (MuJoCo conventions)."""

    pos: tuple[float, float, float]
    quat: tuple[float, float, float, float]  # wxyz; local +Z is the axis
    radius: float
    half_height: float  # cylindrical half-length (excludes hemispherical caps)


@dataclass(frozen=True)
class SphereFit:
    """Sphere center and radius in a host body frame."""

    pos: tuple[float, float, float]
    radius: float


def fit_aabb(points: np.ndarray) -> AABBFit:
    """Fit an axis-aligned bounding box in the same frame as ``points``."""
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {pts.shape}")
    if pts.shape[0] == 0:
        raise ValueError("points must be non-empty")

    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    center = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo)
    return AABBFit(
        pos=tuple(float(x) for x in center),
        half_sizes=tuple(float(x) for x in half),
    )


def fit_sphere(
    points: np.ndarray,
    *,
    coverage_quantile: float = 1.0,
) -> SphereFit:
    """Fit a sphere to a wheel without inflating it to the bounding sphere.

    A tire is a thin disk. The center is the sample centroid and the axle is
    the smallest PCA axis. The radius is the ``coverage_quantile`` of distances
    to that axle, which is the rolling radius. A round cloud (eigenvalues
    within a factor of four) uses the 3D distance instead, so an existing
    sphere is not shrunk.
    """
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {pts.shape}")
    if pts.shape[0] == 0:
        raise ValueError("points must be non-empty")
    if not 0.5 < coverage_quantile <= 1.0:
        raise ValueError(
            f"coverage_quantile must be in (0.5, 1], got {coverage_quantile}"
        )

    centroid = pts.mean(axis=0)
    pos = tuple(float(x) for x in centroid)
    if pts.shape[0] == 1:
        return SphereFit(pos=pos, radius=0.0)

    centered = pts - centroid
    percentile = float(coverage_quantile) * 100.0
    cov = (centered.T @ centered) / max(pts.shape[0] - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    thin = float(eigvals[0])
    mid = float(eigvals[1])
    disk = mid > 1e-16 and thin < 0.25 * mid
    if disk:
        axle = np.asarray(eigvecs[:, 0], dtype=float)
        axle = axle / max(float(np.linalg.norm(axle)), 1e-12)
        axial = centered @ axle
        radial = np.linalg.norm(centered - np.outer(axial, axle), axis=1)
    else:
        radial = np.linalg.norm(centered, axis=1)
    return SphereFit(pos=pos, radius=float(np.percentile(radial, percentile)))


def _quat_wxyz_align_z(direction: np.ndarray) -> np.ndarray:
    """Return wxyz quaternion mapping local +Z onto ``direction``."""
    axis = np.asarray(direction, dtype=float).reshape(3)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    axis = axis / norm
    z = np.array([0.0, 0.0, 1.0])
    rot, _ = sRot.align_vectors(axis.reshape(1, 3), z.reshape(1, 3))
    return np.asarray(rot.as_quat(scalar_first=True), dtype=float)


def fit_capsule_pca(
    points: np.ndarray,
    *,
    coverage_quantile: float = 1.0,
) -> CapsuleFit:
    """Fit a minimum encapsulating capsule along the PCA principal axis.

    Radius is the max distance to the principal axis through the centroid,
    optionally relaxed via ``coverage_quantile`` (1.0 = strict max, 0.92 =
    92nd percentile). Half-height is the shortest cylinder segment whose
    hemispherical caps still cover every point at that radius.
    """
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {pts.shape}")
    if pts.shape[0] == 0:
        raise ValueError("points must be non-empty")

    quantile = float(np.clip(coverage_quantile, 0.5, 1.0))
    percentile = quantile * 100.0
    tail = (1.0 - quantile) * 50.0

    if pts.shape[0] == 1:
        pos = tuple(float(x) for x in pts[0])
        return CapsuleFit(pos=pos, quat=(1.0, 0.0, 0.0, 0.0), radius=0.0, half_height=0.0)

    centroid = pts.mean(axis=0)
    centered = pts - centroid
    cov = (centered.T @ centered) / max(pts.shape[0] - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    axis = np.asarray(eigvecs[:, int(np.argmax(eigvals))], dtype=float)
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm < 1e-12:
        radius = float(np.percentile(np.linalg.norm(centered, axis=1), percentile))
        pos = tuple(float(x) for x in centroid)
        return CapsuleFit(pos=pos, quat=(1.0, 0.0, 0.0, 0.0), radius=radius, half_height=0.0)
    axis = axis / axis_norm

    axial = centered @ axis
    radial = np.linalg.norm(centered - np.outer(axial, axis), axis=1)
    radius = float(np.percentile(radial, percentile))
    if radius < 1e-12:
        radius = 1e-6
        lo = float(np.percentile(axial, tail))
        hi = float(np.percentile(axial, 100.0 - tail))
        center_t = 0.5 * (lo + hi)
        half_height = max(0.0, 0.5 * (hi - lo))
    else:
        slack = np.sqrt(np.clip(radius * radius - radial * radial, 0.0, None))
        lo = float(np.percentile(axial + slack, tail))
        hi = float(np.percentile(axial - slack, 100.0 - tail))
        if lo <= hi:
            center_t = 0.5 * (lo + hi)
            half_height = 0.5 * (hi - lo)
        else:
            lo = float(np.percentile(axial, tail))
            hi = float(np.percentile(axial, 100.0 - tail))
            center_t = 0.5 * (lo + hi)
            half_height = max(0.0, 0.5 * (hi - lo))

    pos = centroid + center_t * axis
    quat = _quat_wxyz_align_z(axis)
    return CapsuleFit(
        pos=tuple(float(x) for x in pos),
        quat=tuple(float(x) for x in quat),
        radius=radius,
        half_height=float(half_height),
    )


def _capsule_axis(fit: CapsuleFit) -> np.ndarray:
    return sRot.from_quat(fit.quat, scalar_first=True).apply([0.0, 0.0, 1.0])


def _capsule_tips(
    fit: CapsuleFit,
    *,
    radius_scale: float = 1.0,
    height_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the hemispherical end points along the capsule axis."""
    pos = np.asarray(fit.pos, dtype=float)
    axis = _capsule_axis(fit)
    radius = fit.radius * radius_scale
    half_height = fit.half_height * height_scale
    extent = half_height + radius
    return pos - extent * axis, pos + extent * axis


def _capsule_centerline_endpoints(fit: CapsuleFit) -> tuple[np.ndarray, np.ndarray]:
    pos = np.asarray(fit.pos, dtype=float)
    axis = _capsule_axis(fit)
    return pos - fit.half_height * axis, pos + fit.half_height * axis


def _bin_masks_equal_count(t_vals: np.ndarray, num_bins: int) -> list[np.ndarray]:
    """Partition points into ``num_bins`` groups with roughly equal counts."""
    n = int(t_vals.shape[0])
    if num_bins < 1:
        raise ValueError(f"num_bins must be >= 1, got {num_bins}")
    if n == 0:
        raise ValueError("t_vals must be non-empty")
    order = np.argsort(t_vals, kind="stable")
    masks: list[np.ndarray] = []
    for k in range(num_bins):
        i0 = (k * n) // num_bins
        i1 = ((k + 1) * n) // num_bins
        if i1 <= i0:
            i1 = min(i0 + 1, n)
        mask = np.zeros(n, dtype=bool)
        mask[order[i0:i1]] = True
        masks.append(mask)
    return masks


def _scaled_local_fit(
    local_fit: CapsuleFit,
    *,
    radius_scale: float,
    height_scale: float,
) -> CapsuleFit:
    return CapsuleFit(
        pos=local_fit.pos,
        quat=local_fit.quat,
        radius=max(local_fit.radius * radius_scale, 1e-6),
        half_height=max(local_fit.half_height * height_scale, 0.0),
    )


def fit_capsule_chain_pca(
    points: np.ndarray,
    num_capsules: int,
    *,
    radius_scale: float = 1.0,
    height_scale: float = 1.0,
    min_points_per_bin: int = 4,
    coverage_quantile: float = 1.0,
) -> list[CapsuleFit]:
    """Fit a chain of capsules with local PCA per spine bin.

    1. Global PCA defines the spine used to partition points.
    2. Points are binned by equal count along that spine.
    3. Each bin gets an independent local PCA capsule (no shared chord radius
       inflation across bins).
    """
    if num_capsules < 1:
        raise ValueError(f"num_capsules must be >= 1, got {num_capsules}")

    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {pts.shape}")
    if pts.shape[0] == 0:
        raise ValueError("points must be non-empty")

    global_fit = fit_capsule_pca(pts, coverage_quantile=coverage_quantile)
    if num_capsules == 1:
        return split_capsule_fit(
            global_fit,
            1,
            radius_scale=radius_scale,
            height_scale=height_scale,
        )

    global_axis = _capsule_axis(global_fit)
    global_half_height = global_fit.half_height * height_scale
    cline_start = np.asarray(global_fit.pos, dtype=float) - global_half_height * global_axis
    cline_end = np.asarray(global_fit.pos, dtype=float) + global_half_height * global_axis
    spine = cline_end - cline_start
    spine_len = float(np.linalg.norm(spine))
    if spine_len < 1e-12:
        return split_capsule_fit(
            global_fit,
            1,
            radius_scale=radius_scale,
            height_scale=height_scale,
        )

    spine_dir = spine / spine_len
    t_vals = np.clip((pts - cline_start) @ spine_dir / spine_len, 0.0, 1.0)
    bin_masks = _bin_masks_equal_count(t_vals, num_capsules)

    segments: list[CapsuleFit] = []
    for k in range(num_capsules):
        bin_pts = pts[bin_masks[k]]
        if bin_pts.shape[0] < min_points_per_bin:
            pad = 0.5 / num_capsules
            t0 = k / num_capsules
            t1 = (k + 1) / num_capsules
            wide_mask = (t_vals >= max(0.0, t0 - pad)) & (
                t_vals <= min(1.0, t1 + pad)
            )
            bin_pts = pts[wide_mask]
        if bin_pts.shape[0] == 0:
            bin_pts = pts
        local_fit = fit_capsule_pca(bin_pts, coverage_quantile=coverage_quantile)
        segments.append(
            _scaled_local_fit(
                local_fit,
                radius_scale=radius_scale,
                height_scale=height_scale,
            )
        )
    return segments


def split_capsule_fit(
    fit: CapsuleFit,
    num_capsules: int,
    *,
    radius_scale: float = 1.0,
    height_scale: float = 1.0,
) -> list[CapsuleFit]:
    """Split a capsule into ``num_capsules`` chained segments of equal length.

    Segment endpoints tile the original capsule from tip to tip: the first
    segment starts at the original start, the last ends at the original end,
    and adjacent segments share a joint.
    """
    if num_capsules < 1:
        raise ValueError(f"num_capsules must be >= 1, got {num_capsules}")

    radius = fit.radius * radius_scale
    if num_capsules == 1:
        return [
            CapsuleFit(
                pos=fit.pos,
                quat=fit.quat,
                radius=radius,
                half_height=fit.half_height * height_scale,
            )
        ]

    start, end = _capsule_tips(
        fit, radius_scale=radius_scale, height_scale=height_scale
    )
    axis = _capsule_axis(fit)
    quat = fit.quat
    segments: list[CapsuleFit] = []
    for i in range(num_capsules):
        t0 = i / num_capsules
        t1 = (i + 1) / num_capsules
        seg_start = start + t0 * (end - start)
        seg_end = start + t1 * (end - start)
        seg_len = float(np.linalg.norm(seg_end - seg_start))
        mid = 0.5 * (seg_start + seg_end)
        seg_half_height = max(0.0, 0.5 * seg_len - radius)
        segments.append(
            CapsuleFit(
                pos=tuple(float(x) for x in mid),
                quat=quat,
                radius=radius,
                half_height=seg_half_height,
            )
        )
    return segments


def _resolve_group_host(
    *,
    label: str,
    geom_names: list[str],
    geoms_by_name: dict[str, mujoco.MjsGeom],
    body_paths: list[str | None] | None,
    group_idx: int,
    spec: mujoco.MjSpec,
) -> tuple[str, mujoco.MjsBody, mujoco.MjsGeom]:
    missing = [n for n in geom_names if n not in geoms_by_name]
    if missing:
        raise ValueError(f"{label}: geom(s) not found: {missing}")

    first_spec_geom = geoms_by_name[geom_names[0]]
    host_path = (
        body_paths[group_idx]
        if body_paths is not None and body_paths[group_idx] is not None
        else first_spec_geom.parent.name
    )
    if not host_path:
        raise ValueError(f"{label}: host body for group {geom_names} has empty name")
    host_body = spec.body(host_path)
    if host_body is None:
        raise ValueError(f"{label}: body {host_path!r} not found")
    return host_path, host_body, first_spec_geom


def _sample_group_points_in_body(
    *,
    label: str,
    geom_names: list[str],
    host_path: str,
    model: mujoco.MjModel,
    data: mujoco.MjData,
) -> np.ndarray:
    host_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, host_path)
    if host_id < 0:
        raise ValueError(f"{label}: compiled model missing body {host_path!r}")
    body_xpos = np.asarray(data.xpos[host_id], dtype=float)
    body_xmat = np.asarray(data.xmat[host_id], dtype=float).reshape(3, 3)

    point_chunks: list[np.ndarray] = []
    for name in geom_names:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if gid < 0:
            raise ValueError(f"{label}: compiled model missing geom {name!r}")
        point_chunks.append(geom_points_world(model, data, gid))
    return points_in_body_frame(np.vstack(point_chunks), body_xpos, body_xmat)


def _copy_contact_attrs(dst: mujoco.MjsGeom, template: mujoco.MjsGeom) -> None:
    dst.contype = template.contype
    dst.conaffinity = template.conaffinity
    dst.condim = template.condim
    dst.friction = template.friction
    dst.group = template.group
    dst.density = template.density


def _default_approx_rgba(
    template: mujoco.MjsGeom,
    rgba: tuple[float, float, float, float] | None,
) -> tuple[float, float, float, float]:
    if rgba is not None:
        return rgba
    color = np.asarray(template.rgba, dtype=float).copy()
    color[3] = min(float(color[3]), 0.5)
    return tuple(float(x) for x in color)


class ApproximateWithAABB(Transform):
    """Add an axis-aligned box approximating each group of geoms.

    Points are sampled from the target geoms and expressed in a host body frame
    at qpos0. The fitted box is axis-aligned in that frame (identity quat).

    Parameters
    ----------
    groups:
        Each inner list is one box: the named geoms it approximates.
    names:
        Optional box geom names (defaults to ``{first}_aabb``).
    body_paths:
        Optional host body for each group (defaults to the parent of the first
        geom).
    replace:
        If True (default), delete the original geoms after adding the box.
    size_scale:
        Uniform or per-axis multiplier applied to fitted half-extents
        (default 1.0).
    rgba:
        Box color; defaults to the first geom's rgba with alpha 0.5.

    Example
    -------
    ::

        ApproximateWithAABB(
            [["link_collision"]],
            names=["link_box"],
            replace=True,
        )
    """

    def __init__(
        self,
        groups: list[list[str]],
        *,
        names: list[str] | None = None,
        body_paths: list[str | None] | None = None,
        replace: bool = True,
        size_scale: float | tuple[float, float, float] = 1.0,
        rgba: tuple[float, float, float, float] | None = None,
        param: str | None = None,
    ) -> None:
        if not groups:
            raise ValueError("ApproximateWithAABB requires at least one geom group")
        for i, group in enumerate(groups):
            if not group:
                raise ValueError(f"ApproximateWithAABB: group {i} is empty")
        if isinstance(size_scale, (int, float)):
            scale = (float(size_scale),) * 3
        else:
            scale = tuple(float(x) for x in size_scale)
            if len(scale) != 3:
                raise ValueError("size_scale must be a float or a length-3 tuple")
        if any(s <= 0.0 for s in scale):
            raise ValueError(f"size_scale components must be > 0, got {scale}")
        self.groups = [list(g) for g in groups]
        self.names = list(names) if names is not None else None
        self.body_paths = list(body_paths) if body_paths is not None else None
        self.replace = bool(replace)
        self.size_scale = scale
        self.rgba = rgba
        self.param = param
        if self.names is not None and len(self.names) != len(self.groups):
            raise ValueError("names must have the same length as groups")
        if self.body_paths is not None and len(self.body_paths) != len(self.groups):
            raise ValueError("body_paths must have the same length as groups")

    def transform(self, asset: MujocoAsset) -> MujocoAsset:
        spec = asset.spec.copy()
        geoms_by_name = {g.name: g for g in spec.geoms if g.name}
        planned: list[tuple[list[str], str, str, AABBFit, mujoco.MjsGeom]] = []

        model = compile_asset_spec(asset, spec)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

        for group_idx, geom_names in enumerate(self.groups):
            host_path, _, first_spec_geom = _resolve_group_host(
                label="ApproximateWithAABB",
                geom_names=geom_names,
                geoms_by_name=geoms_by_name,
                body_paths=self.body_paths,
                group_idx=group_idx,
                spec=spec,
            )
            points_body = _sample_group_points_in_body(
                label="ApproximateWithAABB",
                geom_names=geom_names,
                host_path=host_path,
                model=model,
                data=data,
            )
            fit = fit_aabb(points_body)
            box_name = (
                self.names[group_idx]
                if self.names is not None
                else f"{geom_names[0]}_aabb"
            )
            planned.append((geom_names, box_name, host_path, fit, first_spec_geom))

        for geom_names, box_name, host_path, fit, template in planned:
            if self.replace:
                for name in geom_names:
                    geom = geoms_by_name.get(name)
                    if geom is not None:
                        spec.delete(geom)
                        geoms_by_name.pop(name, None)

            host_body = spec.body(host_path)
            assert host_body is not None
            box = host_body.add_geom()
            box.name = box_name
            box.type = mujoco.mjtGeom.mjGEOM_BOX
            box.size = tuple(
                half * scale for half, scale in zip(fit.half_sizes, self.size_scale)
            )
            box.pos = fit.pos
            box.quat = (1.0, 0.0, 0.0, 0.0)
            _copy_contact_attrs(box, template)
            box.rgba = _default_approx_rgba(template, self.rgba)

        spec.compile()
        metadata = asset.metadata
        if self.param is not None:
            metadata = append_editable_approx(
                metadata,
                EditableApprox(
                    param=self.param,
                    kind="aabb",
                    targets=tuple(name for _, name, _, _, _ in planned),
                ),
            )
        return replace(asset, spec=spec, metadata=metadata)


class ApproximateWithCapsule(Transform):
    """Add a PCA capsule approximating each group of geoms.

    For every group, samples points from the target geoms (mesh vertices or
    primitive surface samples), fits a PCA-aligned encapsulating capsule, and
    attaches it to a host body. Optionally deletes the original geoms.

    Parameters
    ----------
    groups:
        Each inner list is one capsule: the named geoms it approximates.
    names:
        Optional capsule geom names (defaults to ``{first}_capsule``).
    body_paths:
        Optional host body for each group (defaults to the parent of the first
        geom). Points are expressed in that body frame at the model's default
        configuration (qpos0).
    replace:
        If True (default), delete the original geoms after adding the capsule.
    radius_scale:
        Multiplier applied to the fitted capsule radius (default 1.0).
    height_scale:
        Multiplier applied to the fitted cylindrical half-height (default 1.0).
    num_capsules:
        Number of chained capsules per group (default 1). When > 1, points are
        binned along the global PCA spine and locally refit per bin.
    min_points_per_bin:
        Minimum samples per spine bin before widening the bin window (default 4).
    coverage_quantile:
        Quantile used when fitting each local capsule radius/extent in ``(0.5,
        1]`` (default 1.0). ``1.0`` strictly contains all sample points; lower
        values tighten the fit but can leave gaps in multi-capsule chains.
    rgba:
        Capsule color; defaults to the first geom's rgba with alpha 0.5.

    Example
    -------
    ::

        ApproximateWithCapsule(
            [["finger_collision"]],
            names=["finger_capsule"],
            replace=True,
            radius_scale=0.95,
        )
    """

    def __init__(
        self,
        groups: list[list[str]],
        *,
        names: list[str] | None = None,
        body_paths: list[str | None] | None = None,
        replace: bool = True,
        radius_scale: float = 1.0,
        height_scale: float = 1.0,
        num_capsules: int = 1,
        min_points_per_bin: int = 4,
        coverage_quantile: float = 1.0,
        rgba: tuple[float, float, float, float] | None = None,
        param: str | None = None,
    ) -> None:
        if not groups:
            raise ValueError("ApproximateWithCapsule requires at least one geom group")
        for i, group in enumerate(groups):
            if not group:
                raise ValueError(f"ApproximateWithCapsule: group {i} is empty")
        if radius_scale <= 0.0:
            raise ValueError(f"radius_scale must be > 0, got {radius_scale}")
        if height_scale < 0.0:
            raise ValueError(f"height_scale must be >= 0, got {height_scale}")
        if num_capsules < 1:
            raise ValueError(f"num_capsules must be >= 1, got {num_capsules}")
        if min_points_per_bin < 1:
            raise ValueError(
                f"min_points_per_bin must be >= 1, got {min_points_per_bin}"
            )
        if not 0.5 < coverage_quantile <= 1.0:
            raise ValueError(
                f"coverage_quantile must be in (0.5, 1], got {coverage_quantile}"
            )
        self.groups = [list(g) for g in groups]
        self.names = list(names) if names is not None else None
        self.body_paths = list(body_paths) if body_paths is not None else None
        self.replace = bool(replace)
        self.radius_scale = float(radius_scale)
        self.height_scale = float(height_scale)
        self.num_capsules = int(num_capsules)
        self.min_points_per_bin = int(min_points_per_bin)
        self.coverage_quantile = float(coverage_quantile)
        self.rgba = rgba
        self.param = param
        if self.names is not None and len(self.names) != len(self.groups):
            raise ValueError("names must have the same length as groups")
        if self.body_paths is not None and len(self.body_paths) != len(self.groups):
            raise ValueError("body_paths must have the same length as groups")

    def transform(self, asset: MujocoAsset) -> MujocoAsset:
        spec = asset.spec.copy()
        geoms_by_name = {g.name: g for g in spec.geoms if g.name}
        planned: list[
            tuple[list[str], list[str], str, list[CapsuleFit], mujoco.MjsGeom]
        ] = []

        model = compile_asset_spec(asset, spec)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

        for group_idx, geom_names in enumerate(self.groups):
            host_path, _, first_spec_geom = _resolve_group_host(
                label="ApproximateWithCapsule",
                geom_names=geom_names,
                geoms_by_name=geoms_by_name,
                body_paths=self.body_paths,
                group_idx=group_idx,
                spec=spec,
            )
            points_body = _sample_group_points_in_body(
                label="ApproximateWithCapsule",
                geom_names=geom_names,
                host_path=host_path,
                model=model,
                data=data,
            )
            base_name = (
                self.names[group_idx]
                if self.names is not None
                else f"{geom_names[0]}_capsule"
            )
            if self.num_capsules == 1:
                capsule_names = [base_name]
            else:
                capsule_names = [f"{base_name}_{i}" for i in range(self.num_capsules)]
            segment_fits = fit_capsule_chain_pca(
                points_body,
                self.num_capsules,
                radius_scale=self.radius_scale,
                height_scale=self.height_scale,
                min_points_per_bin=self.min_points_per_bin,
                coverage_quantile=self.coverage_quantile,
            )
            planned.append(
                (geom_names, capsule_names, host_path, segment_fits, first_spec_geom)
            )

        for geom_names, capsule_names, host_path, segment_fits, template in planned:
            if self.replace:
                for name in geom_names:
                    geom = geoms_by_name.get(name)
                    if geom is not None:
                        spec.delete(geom)
                        geoms_by_name.pop(name, None)

            host_body = spec.body(host_path)
            assert host_body is not None
            for capsule_name, fit in zip(capsule_names, segment_fits):
                capsule = host_body.add_geom()
                capsule.name = capsule_name
                capsule.type = mujoco.mjtGeom.mjGEOM_CAPSULE
                capsule.size = (fit.radius, fit.half_height, 0.0)
                capsule.pos = fit.pos
                capsule.quat = fit.quat
                _copy_contact_attrs(capsule, template)
                capsule.classname = template.classname
                capsule.rgba = _default_approx_rgba(template, self.rgba)

        spec.compile()
        metadata = asset.metadata
        if self.param is not None:
            metadata = append_editable_approx(
                metadata,
                EditableApprox(
                    param=self.param,
                    kind="capsule",
                    targets=tuple(
                        name
                        for _, capsule_names, _, _, _ in planned
                        for name in capsule_names
                    ),
                ),
            )
        return replace(asset, spec=spec, metadata=metadata)


class ApproximateWithSphere(Transform):
    """Replace each geom group with a sphere, for mesh wheels.

    Mesh tires are expensive in contact. The fitted radius is the rolling
    radius (distance to the axle), so the sphere meets the ground where the
    tire did. It is thicker than the disk; that is the cost of a single
    primitive. ``classname`` and contact parameters are copied from the first
    geom in the group.

    Parameters
    ----------
    groups:
        Each inner list is one sphere: the named geoms it approximates.
    names:
        Optional sphere geom names (defaults to ``{first}_sphere``). Keep the
        original collision name when replacing a wheel so ``.*_collision.*``
        patterns still match.
    body_paths:
        Optional host body for each group (defaults to the parent of the first
        geom). Points are expressed in that body frame at qpos0.
    replace:
        If True (default), delete the original geoms after adding the sphere.
    radius_scale:
        Multiplier applied to the fitted radius (default 1.0).
    coverage_quantile:
        Quantile of axle distances in ``(0.5, 1]`` (default 1.0). ``1.0``
        keeps the outer tread; lower values ignore a few sticking vertices.
    rgba:
        Sphere color; defaults to the first geom's rgba with alpha 0.5.

    Example
    -------
    ::

        ApproximateWithSphere(
            [["FL_foot_collision0"]],
            names=["FL_foot_collision0"],
            replace=True,
        )
    """

    def __init__(
        self,
        groups: list[list[str]],
        *,
        names: list[str] | None = None,
        body_paths: list[str | None] | None = None,
        replace: bool = True,
        radius_scale: float = 1.0,
        coverage_quantile: float = 1.0,
        rgba: tuple[float, float, float, float] | None = None,
        param: str | None = None,
    ) -> None:
        if not groups:
            raise ValueError("ApproximateWithSphere requires at least one geom group")
        for i, group in enumerate(groups):
            if not group:
                raise ValueError(f"ApproximateWithSphere: group {i} is empty")
        if radius_scale <= 0.0:
            raise ValueError(f"radius_scale must be > 0, got {radius_scale}")
        if not 0.5 < coverage_quantile <= 1.0:
            raise ValueError(
                f"coverage_quantile must be in (0.5, 1], got {coverage_quantile}"
            )
        self.groups = [list(g) for g in groups]
        self.names = list(names) if names is not None else None
        self.body_paths = list(body_paths) if body_paths is not None else None
        self.replace = bool(replace)
        self.radius_scale = float(radius_scale)
        self.coverage_quantile = float(coverage_quantile)
        self.rgba = rgba
        self.param = param
        if self.names is not None and len(self.names) != len(self.groups):
            raise ValueError("names must have the same length as groups")
        if self.body_paths is not None and len(self.body_paths) != len(self.groups):
            raise ValueError("body_paths must have the same length as groups")

    def transform(self, asset: MujocoAsset) -> MujocoAsset:
        spec = asset.spec.copy()
        geoms_by_name = {g.name: g for g in spec.geoms if g.name}
        planned: list[tuple[list[str], str, str, SphereFit, mujoco.MjsGeom]] = []

        model = compile_asset_spec(asset, spec)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

        for group_idx, geom_names in enumerate(self.groups):
            host_path, _, first_spec_geom = _resolve_group_host(
                label="ApproximateWithSphere",
                geom_names=geom_names,
                geoms_by_name=geoms_by_name,
                body_paths=self.body_paths,
                group_idx=group_idx,
                spec=spec,
            )
            points_body = _sample_group_points_in_body(
                label="ApproximateWithSphere",
                geom_names=geom_names,
                host_path=host_path,
                model=model,
                data=data,
            )
            fit = fit_sphere(points_body, coverage_quantile=self.coverage_quantile)
            sphere_name = (
                self.names[group_idx]
                if self.names is not None
                else f"{geom_names[0]}_sphere"
            )
            planned.append((geom_names, sphere_name, host_path, fit, first_spec_geom))

        for geom_names, sphere_name, host_path, fit, template in planned:
            if self.replace:
                for name in geom_names:
                    geom = geoms_by_name.get(name)
                    if geom is not None:
                        spec.delete(geom)
                        geoms_by_name.pop(name, None)

            host_body = spec.body(host_path)
            assert host_body is not None
            sphere = host_body.add_geom()
            sphere.name = sphere_name
            sphere.type = mujoco.mjtGeom.mjGEOM_SPHERE
            sphere.size = (fit.radius * self.radius_scale, 0.0, 0.0)
            sphere.pos = fit.pos
            _copy_contact_attrs(sphere, template)
            sphere.classname = template.classname
            sphere.rgba = _default_approx_rgba(template, self.rgba)

        spec.compile()
        metadata = asset.metadata
        if self.param is not None:
            metadata = append_editable_approx(
                metadata,
                EditableApprox(
                    param=self.param,
                    kind="sphere",
                    targets=tuple(name for _, name, _, _, _ in planned),
                ),
            )
        return replace(asset, spec=spec, metadata=metadata)


@dataclass(frozen=True)
class RoundedWheelFit:
    """Disk swept by a sphere, in the host body frame.

    ``radius`` is the rolling radius. ``half_width`` is the sphere radius, and
    the axial half-extent of the solid. ``center`` lies on the spin ``axis``.
    """

    body: str
    geoms: tuple[str, ...]
    radius: float
    half_width: float
    center: tuple[float, float, float]
    axis: tuple[float, float, float]


def fit_rounded_wheel(
    points: np.ndarray,
    axis: tuple[float, float, float] | np.ndarray,
    *,
    coverage_quantile: float = 1.0,
) -> tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    float,
    float,
]:
    """Fit a rounded wheel to points already expressed in the body frame.

    The spin axis is fixed. Its line passes through the center of the point
    extent in the plane normal to that axis, so a tire mounted outboard of the
    body origin keeps that offset and a few extra samples on one side do not
    pull the axle. ``radius`` is the ``coverage_quantile`` of distances to the
    axis. ``half_width`` is half the axial extent at the same quantile, which
    is the sphere radius of the disk sweep.
    """
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {pts.shape}")
    if pts.shape[0] < 4:
        raise ValueError(f"rounded wheel fit needs at least 4 points, got {pts.shape[0]}")
    if not 0.5 < coverage_quantile <= 1.0:
        raise ValueError(
            f"coverage_quantile must be in (0.5, 1], got {coverage_quantile}"
        )
    direction = np.asarray(axis, dtype=float).reshape(3)
    norm = float(np.linalg.norm(direction))
    if norm < 1e-12:
        raise ValueError("rounded wheel axis must be non-zero")
    direction = direction / norm

    axial = pts @ direction
    perp = pts - np.outer(axial, direction)
    helper = np.array([1.0, 0.0, 0.0]) if abs(direction[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    lateral = np.cross(direction, helper)
    lateral = lateral / float(np.linalg.norm(lateral))
    binormal = np.cross(direction, lateral)
    plane = np.stack((perp @ lateral, perp @ binormal), axis=1)
    percentile = float(coverage_quantile) * 100.0
    tail = (1.0 - float(coverage_quantile)) * 50.0
    plane_lo = np.percentile(plane, tail, axis=0)
    plane_hi = np.percentile(plane, 100.0 - tail, axis=0)
    plane_mid = 0.5 * (plane_lo + plane_hi)
    axis_origin = plane_mid[0] * lateral + plane_mid[1] * binormal
    radial = np.linalg.norm(perp - axis_origin, axis=1)
    lo = float(np.percentile(axial, tail))
    hi = float(np.percentile(axial, 100.0 - tail))
    center_t = 0.5 * (lo + hi)
    half_width = 0.5 * (hi - lo)
    radius = float(np.percentile(radial, percentile))
    center = axis_origin + center_t * direction
    return (
        tuple(float(x) for x in center),
        tuple(float(x) for x in direction),
        radius,
        half_width,
    )


def _rounded_wheel_from_cylinder(
    geom: mujoco.MjsGeom,
    axis: np.ndarray,
) -> tuple[tuple[float, float, float], tuple[float, float, float], float, float] | None:
    """Exact fit when ``geom`` is one cylinder spinning about ``axis``."""
    if int(geom.type) != int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        return None
    rotation = sRot.from_quat(np.asarray(geom.quat, dtype=float), scalar_first=True)
    cyl_axis = np.asarray(rotation.apply([0.0, 0.0, 1.0]), dtype=float)
    cyl_axis = cyl_axis / max(float(np.linalg.norm(cyl_axis)), 1e-12)
    if abs(float(np.dot(cyl_axis, axis))) < 1.0 - 1e-4:
        raise ValueError(
            f"cylinder {geom.name!r} axis {tuple(float(x) for x in cyl_axis)} "
            f"is not aligned with {tuple(float(x) for x in axis)}"
        )
    radius = float(geom.size[0])
    half_width = float(geom.size[1])
    center = tuple(float(x) for x in geom.pos)
    return center, tuple(float(x) for x in axis), radius, half_width


class FitRoundedWheels(Transform):
    """Record a rounded-wheel fit for each geom group without editing geoms.

    A rounded wheel is not a MuJoCo primitive, so the MJCF collision geom is
    left unchanged. The fit is stored on ``asset.metadata["rounded_wheels"]``
    and ``MujocoAsset.save`` writes it to ``rounded_wheels.json``.

    A group that is a single cylinder uses that cylinder's radius, half-length,
    and center. Any other group is fit from its mesh vertices in the host body
    frame. The spin axis is that body's axis (default +Y).

    Parameters
    ----------
    groups:
        Each inner list is one wheel.
    body_paths:
        Optional host body for each group (defaults to the parent of the first
        geom).
    axis:
        Spin axis in the host body frame (default ``(0, 1, 0)``).
    coverage_quantile:
        Quantile of radial and axial extent in ``(0.5, 1]`` (default 1.0).
        Cylinder groups ignore it and use the primitive size.
    """

    def __init__(
        self,
        groups: list[list[str]],
        *,
        body_paths: list[str | None] | None = None,
        axis: tuple[float, float, float] = (0.0, 1.0, 0.0),
        coverage_quantile: float = 1.0,
    ) -> None:
        if not groups:
            raise ValueError("FitRoundedWheels requires at least one geom group")
        for i, group in enumerate(groups):
            if not group:
                raise ValueError(f"FitRoundedWheels: group {i} is empty")
        direction = np.asarray(axis, dtype=float).reshape(3)
        norm = float(np.linalg.norm(direction))
        if norm < 1e-12:
            raise ValueError("axis must be non-zero")
        if not 0.5 < coverage_quantile <= 1.0:
            raise ValueError(
                f"coverage_quantile must be in (0.5, 1], got {coverage_quantile}"
            )
        self.groups = [list(g) for g in groups]
        self.body_paths = list(body_paths) if body_paths is not None else None
        self.axis = tuple(float(x) for x in (direction / norm))
        self.coverage_quantile = float(coverage_quantile)
        if self.body_paths is not None and len(self.body_paths) != len(self.groups):
            raise ValueError("body_paths must have the same length as groups")

    def transform(self, asset: MujocoAsset) -> MujocoAsset:
        spec = asset.spec
        geoms_by_name = {g.name: g for g in spec.geoms if g.name}
        axis = np.asarray(self.axis, dtype=float)
        fits: list[RoundedWheelFit] = []

        model = compile_asset_spec(asset, spec)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

        for group_idx, geom_names in enumerate(self.groups):
            host_path, _, first_geom = _resolve_group_host(
                label="FitRoundedWheels",
                geom_names=geom_names,
                geoms_by_name=geoms_by_name,
                body_paths=self.body_paths,
                group_idx=group_idx,
                spec=spec,
            )
            analytic = None
            if len(geom_names) == 1:
                analytic = _rounded_wheel_from_cylinder(first_geom, axis)
            if analytic is None:
                points = _sample_group_hull_points_in_body(
                    label="FitRoundedWheels",
                    geom_names=geom_names,
                    host_path=host_path,
                    model=model,
                    data=data,
                )
                center, fitted_axis, radius, half_width = fit_rounded_wheel(
                    points, axis, coverage_quantile=self.coverage_quantile
                )
            else:
                center, fitted_axis, radius, half_width = analytic
            if not 0.0 < half_width < radius:
                raise ValueError(
                    f"FitRoundedWheels: {host_path} fit has radius {radius} "
                    f"and half_width {half_width}; need 0 < half_width < radius"
                )
            fits.append(
                RoundedWheelFit(
                    body=host_path,
                    geoms=tuple(geom_names),
                    radius=radius,
                    half_width=half_width,
                    center=center,
                    axis=fitted_axis,
                )
            )

        previous = list(asset.metadata.get("rounded_wheels", ()))
        bodies = {fit.body for fit in previous}
        overlap = [fit.body for fit in fits if fit.body in bodies]
        if overlap:
            raise ValueError(f"FitRoundedWheels: body already fitted: {overlap}")
        metadata = dict(asset.metadata)
        metadata["rounded_wheels"] = tuple(previous + fits)
        return replace(asset, metadata=metadata)


def _is_visual_geom(geom: mujoco.MjsGeom) -> bool:
    return int(geom.contype) == 0 and int(geom.conaffinity) == 0


def _parse_scale_xyz(
    size_scale: float | tuple[float, float, float],
) -> tuple[float, float, float]:
    if isinstance(size_scale, (int, float)):
        scale = (float(size_scale),) * 3
    else:
        scale = tuple(float(x) for x in size_scale)
        if len(scale) != 3:
            raise ValueError("scale must be a float or a length-3 tuple")
    if any(s <= 0.0 for s in scale):
        raise ValueError(f"scale components must be > 0, got {scale}")
    return scale


def _sample_group_hull_points_in_body(
    *,
    label: str,
    geom_names: list[str],
    host_path: str,
    model: mujoco.MjModel,
    data: mujoco.MjData,
) -> np.ndarray:
    host_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, host_path)
    if host_id < 0:
        raise ValueError(f"{label}: compiled model missing body {host_path!r}")
    body_xpos = np.asarray(data.xpos[host_id], dtype=float)
    body_xmat = np.asarray(data.xmat[host_id], dtype=float).reshape(3, 3)

    point_chunks: list[np.ndarray] = []
    for name in geom_names:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if gid < 0:
            raise ValueError(f"{label}: compiled model missing geom {name!r}")
        point_chunks.append(geom_hull_points_world(model, data, gid))
    return points_in_body_frame(np.vstack(point_chunks), body_xpos, body_xmat)


def _convex_hull_vertices_faces(
    points: np.ndarray,
    *,
    scale: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {pts.shape}")
    if pts.shape[0] < 4:
        raise ValueError(f"convex hull needs at least 4 points, got {pts.shape[0]}")

    hull = trimesh.convex.convex_hull(pts)
    vertices = np.asarray(hull.vertices, dtype=np.float64)
    faces = np.asarray(hull.faces, dtype=np.int32)
    if vertices.shape[0] < 4 or faces.shape[0] < 4:
        raise ValueError("convex hull produced a degenerate mesh")
    centroid = vertices.mean(axis=0)
    vertices = centroid + (vertices - centroid) * np.asarray(scale, dtype=np.float64)
    return vertices, faces


def _unique_mesh_name(spec: mujoco.MjSpec, base: str) -> str:
    used = {mesh.name for mesh in spec.meshes if mesh.name}
    if base not in used:
        return base
    index = 1
    while f"{base}_{index}" in used:
        index += 1
    return f"{base}_{index}"


def _apply_hull_contact_attrs(dst: mujoco.MjsGeom, template: mujoco.MjsGeom) -> None:
    """Collision attrs: keep contact settings from a collision source, else enable contact."""
    dst.friction = template.friction
    dst.condim = template.condim
    dst.classname = template.classname
    dst.solref = template.solref
    dst.solimp = template.solimp
    dst.margin = template.margin
    dst.gap = template.gap
    # Explicit body inertial owns mass; hulls must not add density.
    dst.density = 0
    dst.mass = 0
    if _is_visual_geom(template):
        dst.contype = 1
        dst.conaffinity = 1
        dst.group = template.group
    else:
        dst.contype = template.contype
        dst.conaffinity = template.conaffinity
        dst.group = template.group


class ApproximateWithConvexHull(Transform):
    """Add a convex-hull collision mesh for each group of geoms.

    Vertices from the named geoms are expressed in a host body frame at qpos0,
    hulled, optionally scaled about the hull centroid, and added as an inline
    ``<mesh>`` plus a collision geom at the body origin.

    Visual-only sources are kept. Collision sources are deleted when
    ``replace`` is True (the default), so this can both *add* hulls for
    visual-only links and *replace* existing non-convex collision meshes.

    Parameters
    ----------
    groups:
        Each inner list is one hull: the named geoms it approximates.
    names:
        Optional collision geom names (defaults to ``{first}_collision``).
    body_paths:
        Optional host body for each group (defaults to the parent of the first
        geom).
    replace:
        If True (default), delete source geoms that are already collision.
    scale:
        Uniform or per-axis multiplier applied about the hull centroid
        (default 1.0). Use values < 1 when the raw hull is oversized.
    rgba:
        Collision geom color; defaults to the first geom's rgba with alpha 0.5.

    Example
    -------
    ::

        ApproximateWithConvexHull(
            [["link2_anodized_grey_visual", "link2_hardware_black_visual"]],
            names=["link2_collision0"],
            body_paths=["link2"],
            scale=0.9,
        )
    """

    def __init__(
        self,
        groups: list[list[str]],
        *,
        names: list[str] | None = None,
        body_paths: list[str | None] | None = None,
        replace: bool = True,
        scale: float | tuple[float, float, float] = 1.0,
        rgba: tuple[float, float, float, float] | None = None,
        param: str | None = None,
    ) -> None:
        if not groups:
            raise ValueError(
                "ApproximateWithConvexHull requires at least one geom group"
            )
        for i, group in enumerate(groups):
            if not group:
                raise ValueError(f"ApproximateWithConvexHull: group {i} is empty")
        self.groups = [list(g) for g in groups]
        self.names = list(names) if names is not None else None
        self.body_paths = list(body_paths) if body_paths is not None else None
        self.replace = bool(replace)
        self.scale = _parse_scale_xyz(scale)
        self.rgba = rgba
        self.param = param
        if self.names is not None and len(self.names) != len(self.groups):
            raise ValueError("names must have the same length as groups")
        if self.body_paths is not None and len(self.body_paths) != len(self.groups):
            raise ValueError("body_paths must have the same length as groups")

    def transform(self, asset: MujocoAsset) -> MujocoAsset:
        spec = asset.spec.copy()
        geoms_by_name = {g.name: g for g in spec.geoms if g.name}
        planned: list[
            tuple[list[str], str, str, np.ndarray, np.ndarray, mujoco.MjsGeom]
        ] = []

        model = compile_asset_spec(asset, spec)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

        for group_idx, geom_names in enumerate(self.groups):
            host_path, _, first_spec_geom = _resolve_group_host(
                label="ApproximateWithConvexHull",
                geom_names=geom_names,
                geoms_by_name=geoms_by_name,
                body_paths=self.body_paths,
                group_idx=group_idx,
                spec=spec,
            )
            points_body = _sample_group_hull_points_in_body(
                label="ApproximateWithConvexHull",
                geom_names=geom_names,
                host_path=host_path,
                model=model,
                data=data,
            )
            vertices, faces = _convex_hull_vertices_faces(
                points_body, scale=self.scale
            )
            hull_name = (
                self.names[group_idx]
                if self.names is not None
                else f"{geom_names[0]}_collision"
            )
            planned.append(
                (geom_names, hull_name, host_path, vertices, faces, first_spec_geom)
            )

        for geom_names, hull_name, host_path, vertices, faces, template in planned:
            if self.replace:
                for name in geom_names:
                    geom = geoms_by_name.get(name)
                    if geom is not None and not _is_visual_geom(geom):
                        spec.delete(geom)
                        geoms_by_name.pop(name, None)

            mesh = spec.add_mesh()
            mesh.name = _unique_mesh_name(spec, f"{hull_name}_mesh")
            mesh.uservert = np.asarray(vertices, dtype=np.float64).ravel()
            mesh.userface = np.asarray(faces, dtype=np.int32).ravel()

            host_body = spec.body(host_path)
            assert host_body is not None
            hull = host_body.add_geom()
            hull.name = hull_name
            hull.type = mujoco.mjtGeom.mjGEOM_MESH
            hull.meshname = mesh.name
            hull.pos = (0.0, 0.0, 0.0)
            hull.quat = (1.0, 0.0, 0.0, 0.0)
            _apply_hull_contact_attrs(hull, template)
            hull.rgba = _default_approx_rgba(template, self.rgba)
            geoms_by_name[hull_name] = hull

        spec.compile()
        metadata = asset.metadata
        if self.param is not None:
            metadata = append_editable_approx(
                metadata,
                EditableApprox(
                    param=self.param,
                    kind="hull",
                    targets=tuple(name for _, name, _, _, _, _ in planned),
                ),
            )
        return replace(asset, spec=spec, metadata=metadata)
