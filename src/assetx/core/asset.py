from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
import json
import shutil
import xml.etree.ElementTree as ET
from typing import Any, Literal

import mujoco
from assetx.conversion.mjcf2urdf import write_urdf

_MESH_CONTENT_TYPES = {"stl": "model/stl"}


def _convert_mesh_file(src: Path, dest: Path, mesh_format: str) -> None:
    import trimesh

    # process=False keeps the vertex order/positions MuJoCo would load.
    mesh = trimesh.load(str(src), force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError(f"Cannot convert {src} to {mesh_format}: no triangles")
    mesh.export(str(dest), file_type=mesh_format)


def _write_rounded_wheels(path: Path, wheels: Any) -> None:
    """Write ``FitRoundedWheels`` records beside ``model.xml``."""
    payload = {
        "wheels": [
            {
                "body": wheel.body,
                "geoms": list(wheel.geoms),
                "radius": wheel.radius,
                "half_width": wheel.half_width,
                "center": list(wheel.center),
                "axis": list(wheel.axis),
            }
            for wheel in wheels
        ]
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _class_geom_types(root: ET.Element) -> dict[str | None, str]:
    """Map each default class to the geom type its members inherit.

    ``None`` is the top-level ``<default>``. A class with no ``type`` keeps
    its parent's type; the XML builtin default is sphere.
    """
    types: dict[str | None, str] = {None: "sphere"}

    def walk(elem: ET.Element, inherited: str) -> None:
        own = inherited
        for child in elem:
            if _local_tag(child.tag) == "geom" and child.get("type"):
                own = child.get("type")
                break
        types[elem.get("class")] = own
        for child in elem:
            if _local_tag(child.tag) == "default":
                walk(child, own)

    for child in root:
        if _local_tag(child.tag) == "default":
            walk(child, "sphere")
    return types


def _stamp_inherited_spheres(
    elem: ET.Element,
    parent: ET.Element | None,
    class_types: dict[str | None, str],
    childclass: str | None,
) -> None:
    """Set ``type="sphere"`` on typeless geoms whose inherited type is sphere."""
    tag = _local_tag(elem.tag)
    next_childclass = elem.get("childclass") or childclass if tag == "body" else childclass
    if tag == "geom" and not elem.get("type") and not elem.get("mesh"):
        if parent is not None and _local_tag(parent.tag) == "default":
            key: str | None = parent.get("class")
        else:
            key = elem.get("class") or childclass
        if class_types.get(key, "sphere") == "sphere":
            elem.set("type", "sphere")
    for child in list(elem):
        _stamp_inherited_spheres(child, elem, class_types, next_childclass)


@dataclass(frozen=True)
class JointCfg:
    name: str = ""
    type: str = "free"
    axis: tuple[float, float, float] = (0, 0, 1)
    limited: bool = True
    range: tuple[float, float] = (0, 0)

    def __post_init__(self) -> None:
        if self.type not in {"hinge", "slide", "free", "fixed"}:
            raise ValueError(f"Invalid joint type: {self.type}")


@dataclass(frozen=True)
class EditablePose:
    """Metadata linking an assembled body, dummy body, or site to a recipe param."""

    param: str
    kind: Literal["body", "site"]
    target: str
    parent: str
    align_to: str | None = None
    has_rotation: bool = True


def append_editable_pose(
    metadata: dict[str, Any], pose: EditablePose
) -> dict[str, Any]:
    """Return a shallow copy of ``metadata`` with ``pose`` appended."""
    updated = dict(metadata)
    poses = list(updated.get("editable_poses", ()))
    poses.append(pose)
    updated["editable_poses"] = poses
    return updated


@dataclass(frozen=True)
class EditableApprox:
    """Metadata linking a collision approximation to a recipe param."""

    param: str
    kind: Literal["capsule", "aabb", "sphere", "hull"]
    targets: tuple[str, ...]


def append_editable_approx(
    metadata: dict[str, Any], approx: EditableApprox
) -> dict[str, Any]:
    """Return a shallow copy of ``metadata`` with ``approx`` appended."""
    updated = dict(metadata)
    approxs = list(updated.get("editable_approximations", ()))
    approxs.append(approx)
    updated["editable_approximations"] = approxs
    return updated


@dataclass(frozen=True)
class MujocoAsset:
    xml_path: Path
    spec: mujoco.MjSpec
    meshdir: Path
    # Sidecar annotations. ``rounded_wheels`` is written by ``FitRoundedWheels``.
    metadata: dict[str, Any] = field(default_factory=dict, compare=False, hash=False)
    # Optional lifetime hook (kept for API compat; assemble no longer uses temp).
    _tmpdir: Any = field(default=None, repr=False, compare=False, hash=False)

    @property
    def model_dir(self) -> Path:
        return self.xml_path.parent

    @property
    def resolved_meshdir(self) -> Path:
        if self.meshdir.is_absolute():
            return self.meshdir
        return (self.model_dir / self.meshdir).resolve()

    @staticmethod
    def from_file(xml_path: str | Path) -> "MujocoAsset":
        path = Path(xml_path).resolve()
        spec = mujoco.MjSpec.from_file(str(path))
        if len(spec.worldbody.bodies) > 1:
            raise ValueError("MujocoAsset must have only one body in the worldbody")
        root_body = spec.worldbody.first_body()
        root_body.pos = (0, 0, 0)
        root_body.quat = (1, 0, 0, 0)
        meshdir = Path(spec.meshdir) if spec.meshdir else Path(".")
        resolved_meshdir = (path.parent / meshdir).resolve()
        if not resolved_meshdir.exists():
            raise FileNotFoundError(f"Meshdir {resolved_meshdir} not found")
        return MujocoAsset(path, spec, meshdir)

    def _resolve_mesh_source(self, mesh_file: str) -> Path:
        path = Path(mesh_file)
        if path.is_absolute():
            return path.resolve()
        for base in (self.resolved_meshdir, self.model_dir):
            candidate = (base / path).resolve()
            if candidate.is_file():
                return candidate
        return (self.resolved_meshdir / path).resolve()

    @staticmethod
    def _rewrite_mesh_files_relative(xml_path: Path, meshdir: Path) -> None:
        """Rewrite absolute ``file=`` attrs under ``meshdir`` to meshdir-relative paths.

        MuJoCo ``MjSpec.to_file`` emits absolute mesh paths from the compiled model.
        Artifacts should stay portable with ``meshdir="meshes"`` + relative files.
        """
        text = xml_path.read_text(encoding="utf-8")
        prefix = str(meshdir.resolve())
        for needle in (prefix + "/", prefix + "\\"):
            text = text.replace(f'file="{needle}', 'file="')
        xml_path.write_text(text, encoding="utf-8")

    @staticmethod
    def _ensure_explicit_sphere_types(xml_path: Path) -> None:
        """Write ``type="sphere"`` only for geoms that really are spheres.

        MuJoCo ``to_file`` omits ``type`` when it matches the geom's default
        class. A capsule in ``class="collision"`` (itself ``type="capsule"``)
        is therefore typeless, and so is a nested class that inherits that
        type. Stamping every typeless geom as a sphere turns those capsules
        into spheres. Spheres that differ from their class default are already
        written with ``type="sphere"``.
        """
        tree = ET.parse(xml_path)
        root = tree.getroot()
        class_types = _class_geom_types(root)
        _stamp_inherited_spheres(root, None, class_types, None)
        tree.write(xml_path, encoding="unicode")
    def save(
        self,
        path: str | Path,
        *,
        copy_meshes: bool = True,
        save_urdf: bool = True,
        save_usd: bool = False,
        mesh_format: Literal["stl"] | None = None,
    ) -> "MujocoAsset":
        """Write ``model.xml`` (and meshes) under ``path``.

        ``save_usd=True`` also converts the saved MJCF to ``path/usd/<model>.usdc``
        in the Isaac Lab layout (see :func:`assetx.conversion.usd.newton.mjcf_to_usd`;
        needs ``uvx`` on PATH).

        Every mesh referenced by the spec is materialized under
        ``path/meshes/{source_dir_name}/{filename}`` with **relative** ``file``
        attributes on disk. Set ``copy_meshes=False`` to symlink each source
        file instead of copying.

        ``mesh_format="stl"`` converts every non-STL mesh to binary STL (geometry
        only; UVs and materials in the source file are dropped). Requires
        ``copy_meshes=True``.
        """
        if mesh_format is not None:
            if mesh_format not in _MESH_CONTENT_TYPES:
                raise ValueError(
                    f"Unsupported mesh_format {mesh_format!r}; "
                    f"expected one of {sorted(_MESH_CONTENT_TYPES)} or None"
                )
            if not copy_meshes:
                raise ValueError("mesh_format requires copy_meshes=True")
        root = Path(path)
        if root.exists() and root.is_file():
            raise ValueError(
                f"path must be a directory, not a file: {path!r}. "
                "Pass the output directory where model.xml and meshes will be written."
            )
        root.mkdir(parents=True, exist_ok=True)

        dest_meshdir = root / "meshes"
        dest_meshdir.mkdir(parents=True, exist_ok=True)

        used_relpaths: set[str] = set()
        materialized: dict[str, Path] = {}
        for mesh in self.spec.meshes:
            if not mesh.file:
                continue
            src = self._resolve_mesh_source(mesh.file)
            if not src.is_file():
                raise FileNotFoundError(
                    f"Mesh file not found: {src} (from {mesh.file!r})"
                )

            # Prefer a stable vendor/package folder name over generic "meshes"/"assets".
            parent_name = src.parent.name or "mesh"
            if parent_name.lower() in {"meshes", "assets", "mesh", "xml", "urdf"}:
                parent_name = src.parent.parent.name or parent_name
            convert = (
                mesh_format is not None
                and src.suffix.lower() != f".{mesh_format}"
            )
            out_name = (
                Path(src.name).with_suffix(f".{mesh_format}").name
                if convert
                else src.name
            )
            rel = Path(parent_name) / out_name
            rel_key = str(rel).replace("\\", "/")
            if rel_key in used_relpaths:
                existing = dest_meshdir / rel
                if existing.exists() and materialized.get(rel_key) == src:
                    # Point compile at the materialized file (absolute).
                    mesh.file = str(existing.resolve())
                    if convert:
                        mesh.content_type = _MESH_CONTENT_TYPES[mesh_format]
                    continue
                stem, suffix = Path(out_name).stem, Path(out_name).suffix
                index = 1
                while True:
                    rel = Path(parent_name) / f"{stem}_{index}{suffix}"
                    rel_key = str(rel).replace("\\", "/")
                    if rel_key not in used_relpaths:
                        break
                    index += 1
            used_relpaths.add(rel_key)
            materialized[rel_key] = src

            dest = dest_meshdir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists() or dest.is_symlink():
                if dest.is_dir() and not dest.is_symlink():
                    shutil.rmtree(dest)
                else:
                    dest.unlink()
            if convert:
                _convert_mesh_file(src, dest, mesh_format)
                mesh.content_type = _MESH_CONTENT_TYPES[mesh_format]
            elif copy_meshes:
                shutil.copy2(src, dest)
            else:
                dest.symlink_to(src)

            # Absolute into the output tree so compile/to_file succeed without chdir.
            mesh.file = str(dest.resolve())

        self.spec.meshdir = "meshes"
        # to_file requires a compiled model and writes absolute mesh paths.
        self.spec.compile()
        requested_xml = root / "model.xml"
        self.spec.to_file(str(requested_xml))

        if requested_xml.exists():
            output_xml = requested_xml
        else:
            xml_candidates = sorted(
                root.glob("*.xml"), key=lambda p: p.stat().st_mtime, reverse=True
            )
            if not xml_candidates:
                raise FileNotFoundError(
                    f"No XML file written to output directory {root}"
                )
            output_xml = xml_candidates[0]

        self._rewrite_mesh_files_relative(output_xml, dest_meshdir)
        self._ensure_explicit_sphere_types(output_xml)

        if save_urdf:
            # Reload relative XML so the URDF also gets portable mesh paths.
            rel_spec = mujoco.MjSpec.from_file(str(output_xml))
            write_urdf(
                rel_spec,
                output_xml.with_suffix(".urdf"),
                robot_name=rel_spec.modelname or output_xml.stem,
                meshdir="meshes",
            )

        if save_usd:
            from assetx.conversion.usd.newton import mjcf_to_usd
            from assetx.conversion.usd.visual_meshes import (
                find_visual_mesh_sources,
                load_visual_mesh_sources,
                write_visual_mesh_sources,
            )

            sources = find_visual_mesh_sources(self.xml_path)
            if sources is not None:
                # Beside model.xml, where mjcf_to_usd looks when no path is passed.
                write_visual_mesh_sources(
                    root / "visual_mesh_sources.json",
                    load_visual_mesh_sources(sources),
                )
            mjcf_to_usd(output_xml, root / "usd")

        saved = MujocoAsset.from_file(output_xml)
        wheels = self.metadata.get("rounded_wheels")
        if wheels:
            saved = replace(saved, metadata=dict(self.metadata))
            _write_rounded_wheels(root / "rounded_wheels.json", wheels)
        return saved
