"""Interactive Viser recipe editor with live reload and AST-safe PARAMS saving."""

from __future__ import annotations

import ast
import copy
import importlib.util
import sys
import threading
import time
import traceback
import argparse
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as sRot

from assetx.core.asset import EditableApprox, EditablePose, MujocoAsset
from assetx.core.preview import (
    _DEFAULT_COLLISION_OPACITY,
    _DEFAULT_FLOAT_CLEARANCE,
    _DEFAULT_VISER_PORT,
    _HULL_COLOR,
    _ViserGeom,
    _body_frame_pose,
    _float_above_ground,
    _geom_collision_hull_trimesh,
    _geom_local_trimesh,
    _geom_rgba_u8,
    _geom_wxyz,
    _is_collision_geom,
    _mesh_opacity,
    apply_rig_joint_values,
    compile_for_preview,
    list_rig_joints,
)

# ---------------------------------------------------------------------------
# AST-based PARAMS read / format / write
# ---------------------------------------------------------------------------


def _find_params_value_node(tree: ast.Module) -> ast.AST:
    """Locate the top-level ``PARAMS = ...`` (or ``PARAMS: ... = ...``) value node."""
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "PARAMS":
                    return node.value
        elif isinstance(node, ast.AnnAssign):
            if (
                isinstance(node.target, ast.Name)
                and node.target.id == "PARAMS"
                and node.value is not None
            ):
                return node.value
    raise ValueError("Recipe file does not define a top-level PARAMS assignment")


def _line_byte_offsets(source_bytes: bytes) -> list[int]:
    """Return 1-indexed line start byte offsets into ``source_bytes``."""
    starts = [0, 0]  # index 0 unused; line 1 starts at byte 0
    idx = 0
    while True:
        nl = source_bytes.find(b"\n", idx)
        if nl < 0:
            break
        idx = nl + 1
        starts.append(idx)
    return starts


def _clean_float(value: float, precision: int) -> float:
    rounded = round(float(value), precision)
    return 0.0 if rounded == 0.0 else rounded


def _format_param_value(value: Any, precision: int) -> str:
    if isinstance(value, float):
        return repr(_clean_float(value, precision))
    if isinstance(value, bool) or isinstance(value, int):
        return repr(value)
    if isinstance(value, (list, tuple)) and all(
        isinstance(x, (int, float)) and not isinstance(x, bool) for x in value
    ):
        cleaned = [
            _clean_float(x, precision) if isinstance(x, float) else x for x in value
        ]
        return repr(cleaned)
    return repr(value)


_APPROX_SLIDER_SPECS: dict[str, tuple[float, float, float]] = {
    "radius_scale": (0.05, 2.0, 0.05),
    "height_scale": (0.0, 2.0, 0.05),
    "coverage_quantile": (0.51, 1.0, 0.01),
    "size_scale": (0.05, 2.0, 0.05),
    "scale": (0.05, 2.0, 0.05),
}
_APPROX_INT_SPECS: dict[str, tuple[int, int]] = {
    "num_capsules": (1, 8),
    "min_points_per_bin": (1, 32),
}


def _coerce_approx_value(original: Any, new: Any) -> Any:
    if isinstance(original, bool):
        return bool(new)
    if isinstance(original, int) and not isinstance(original, bool):
        return int(round(float(new)))
    if isinstance(original, (list, tuple)):
        return [_clean_float(v, 4) for v in new]
    return _clean_float(new, 4)


def _add_approx_field_widget(server: Any, name: str, value: Any) -> Any:
    if isinstance(value, (list, tuple)) and all(
        isinstance(x, (int, float)) and not isinstance(x, bool) for x in value
    ):
        return server.gui.add_vector3(
            name,
            initial_value=tuple(float(x) for x in value),
            step=0.05,
        )
    if name in _APPROX_INT_SPECS or (
        isinstance(value, int) and not isinstance(value, bool)
    ):
        lo, hi = _APPROX_INT_SPECS.get(name, (1, max(8, int(value))))
        return server.gui.add_slider(
            name,
            min=float(lo),
            max=float(max(hi, int(value))),
            step=1.0,
            initial_value=float(int(value)),
        )
    lo, hi, step = _APPROX_SLIDER_SPECS.get(
        name, (0.0, max(2.0, float(value) * 2.0 if value else 1.0), 0.01)
    )
    current = float(value)
    return server.gui.add_slider(
        name,
        min=min(lo, current),
        max=max(hi, current),
        step=step,
        initial_value=current,
    )


def format_params_dict(params: dict[str, Any], *, precision: int = 4) -> str:
    """Format ``PARAMS`` as a clean, diff-friendly Python dict literal."""
    if not params:
        return "{}"
    lines = ["{"]
    for key, entry in params.items():
        if isinstance(entry, dict):
            lines.append(f"    {key!r}: {{")
            for field_name, field_val in entry.items():
                lines.append(
                    f"        {field_name!r}: {_format_param_value(field_val, precision)},"
                )
            lines.append("    },")
        else:
            lines.append(f"    {key!r}: {_format_param_value(entry, precision)},")
    lines.append("}")
    return "\n".join(lines)


def read_recipe_params(recipe_path: str | Path) -> dict[str, Any]:
    """Parse and return the top-level ``PARAMS`` literal dict from a recipe ``.py`` file."""
    path = Path(recipe_path)
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    value_node = _find_params_value_node(tree)
    parsed = ast.literal_eval(value_node)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected PARAMS to be a dict, got {type(parsed).__name__}")
    return parsed


def write_recipe_params(
    recipe_path: str | Path,
    params: dict[str, Any],
    *,
    precision: int = 4,
) -> None:
    """Rewrite only the top-level ``PARAMS = { ... }`` value in ``recipe_path``."""
    path = Path(recipe_path)
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    value_node = _find_params_value_node(tree)
    if (
        value_node.lineno is None
        or value_node.end_lineno is None
        or value_node.col_offset is None
        or value_node.end_col_offset is None
    ):
        raise ValueError("AST node for PARAMS is missing source span information")

    source_bytes = source.encode("utf-8")
    starts = _line_byte_offsets(source_bytes)
    start_byte = starts[value_node.lineno] + value_node.col_offset
    end_byte = starts[value_node.end_lineno] + value_node.end_col_offset

    replacement = format_params_dict(params, precision=precision).encode("utf-8")
    updated_bytes = source_bytes[:start_byte] + replacement + source_bytes[end_byte:]
    path.write_text(updated_bytes.decode("utf-8"), encoding="utf-8")


def add_editor_cli_options(parser: argparse.ArgumentParser) -> None:
    """Add ``--edit`` (and document it) for example-script CLIs."""
    parser.add_argument(
        "--edit",
        action="store_true",
        help="Open the interactive Viser recipe editor for this script.",
    )


def run_editor_if_requested(args: Any, recipe_path: str | Path) -> bool:
    """Launch the recipe editor when ``args.edit`` is set. Returns True if launched."""
    if not getattr(args, "edit", False):
        return False
    launch_recipe_editor(
        recipe_path,
        port=int(getattr(args, "port", _DEFAULT_VISER_PORT)),
        convex_hulls=bool(getattr(args, "convex_hulls", False)),
    )
    return True


# ---------------------------------------------------------------------------
# Coordinate-frame helpers (world gizmo <-> recipe PARAMS)
# ---------------------------------------------------------------------------


def target_world_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    pose: EditablePose,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(pos_w, wxyz_w)`` of an ``EditablePose`` target in world coordinates."""
    if pose.kind == "body":
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, pose.target)
        if body_id < 0:
            raise ValueError(f"EditablePose target body {pose.target!r} not found")
        pos = np.asarray(data.xpos[body_id], dtype=float).copy()
        wxyz = np.asarray(data.xquat[body_id], dtype=float).copy()
        return pos, wxyz
    if pose.kind == "site":
        site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, pose.target)
        if site_id < 0:
            raise ValueError(f"EditablePose target site {pose.target!r} not found")
        pos = np.asarray(data.site_xpos[site_id], dtype=float).copy()
        wxyz = np.zeros(4, dtype=float)
        mujoco.mju_mat2Quat(wxyz, np.asarray(data.site_xmat[site_id], dtype=float))
        return pos, wxyz
    raise ValueError(f"Unknown EditablePose kind: {pose.kind!r}")


def _reference_frame(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    pose: EditablePose,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(origin_w, ref_rot_w)`` for converting a world pose to ``PARAMS``."""
    parent_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, pose.parent)
    if parent_id < 0:
        raise ValueError(f"EditablePose parent body {pose.parent!r} not found")
    origin_w = np.asarray(data.xpos[parent_id], dtype=float)
    parent_rot = np.asarray(data.xmat[parent_id], dtype=float).reshape(3, 3)

    if pose.align_to is None:
        return origin_w, parent_rot
    if pose.align_to == "world":
        return origin_w, np.eye(3, dtype=float)
    ref_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, pose.align_to)
    if ref_id < 0:
        raise ValueError(f"EditablePose align_to body {pose.align_to!r} not found")
    ref_rot = np.asarray(data.xmat[ref_id], dtype=float).reshape(3, 3)
    return origin_w, ref_rot


def world_to_param_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    pose: EditablePose,
    world_pos: np.ndarray,
    world_wxyz: np.ndarray,
    *,
    include_rotation: bool | None = None,
    precision: int = 4,
) -> dict[str, list[float]]:
    """Convert a world-frame ``(pos, wxyz)`` to a ``PARAMS`` entry dict."""
    origin_w, ref_rot = _reference_frame(model, data, pose)
    pos_local = ref_rot.T @ (np.asarray(world_pos, dtype=float) - origin_w)
    result: dict[str, list[float]] = {
        "pos": [_clean_float(v, precision) for v in pos_local]
    }
    want_rot = pose.has_rotation if include_rotation is None else include_rotation
    if want_rot:
        r_world = sRot.from_quat(np.asarray(world_wxyz, dtype=float), scalar_first=True)
        r_local = sRot.from_matrix(ref_rot.T @ r_world.as_matrix())
        rpy = r_local.as_euler("xyz")
        result["rpy"] = [_clean_float(v, precision) for v in rpy]
    return result


def descendant_body_ids(model: mujoco.MjModel, root_body_id: int) -> set[int]:
    """Return ``root_body_id`` and all its descendant body ids in ``model``."""
    descendants = {root_body_id}
    changed = True
    while changed:
        changed = False
        for bid in range(1, model.nbody):
            if bid not in descendants and int(model.body_parentid[bid]) in descendants:
                descendants.add(bid)
                changed = True
    return descendants


# ---------------------------------------------------------------------------
# Recipe module loading
# ---------------------------------------------------------------------------


def load_recipe_module(recipe_path: str | Path) -> ModuleType:
    """Import ``recipe_path`` as a fresh Python module."""
    path = Path(recipe_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Recipe file not found: {path}")
    module_name = f"_assetx_recipe_{path.stem}_{time.time_ns()}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load Python module from {path}")
    module = importlib.util.module_from_spec(spec)
    # Ensure the recipe's directory is importable for relative helper modules.
    recipe_dir = str(path.parent)
    added_path = False
    if recipe_dir not in sys.path:
        sys.path.insert(0, recipe_dir)
        added_path = True
    try:
        spec.loader.exec_module(module)
    finally:
        if added_path and recipe_dir in sys.path:
            sys.path.remove(recipe_dir)
    return module


def _resolve_build_fn(module: ModuleType) -> Any:
    for attr in ("build", "build_recipe"):
        fn = getattr(module, attr, None)
        if callable(fn):
            return fn
    raise AttributeError(
        "Recipe module must define a callable build(params=PARAMS) -> MujocoAsset "
        "(or build_recipe(params))"
    )


def build_recipe_asset(module: ModuleType, params: dict[str, Any]) -> MujocoAsset:
    """Invoke the recipe module's ``build(params)`` entrypoint."""
    fn = _resolve_build_fn(module)
    asset = fn(copy.deepcopy(params))
    if not isinstance(asset, MujocoAsset):
        raise TypeError(
            f"Recipe build() must return MujocoAsset, got {type(asset).__name__}"
        )
    return asset


# ---------------------------------------------------------------------------
# Viser interactive recipe editor
# ---------------------------------------------------------------------------


@dataclass
class _DragSnapshot:
    gizmo_pos0: np.ndarray
    gizmo_rot0: np.ndarray
    items: list[tuple[Any, np.ndarray, np.ndarray]]  # (handle, pos0, rot0)


class PoseHistory:
    """Undo/redo stack of deep-copied ``PARAMS`` snapshots."""

    def __init__(self, initial: dict[str, Any], *, max_len: int = 100) -> None:
        self._max_len = max_len
        self._stack: list[dict[str, Any]] = [copy.deepcopy(initial)]
        self._index: int = 0

    @property
    def current(self) -> dict[str, Any]:
        return copy.deepcopy(self._stack[self._index])

    @property
    def can_undo(self) -> bool:
        return self._index > 0

    @property
    def can_redo(self) -> bool:
        return self._index < len(self._stack) - 1

    def push(self, params: dict[str, Any]) -> bool:
        """Record a new snapshot if it differs from the current one."""
        if params == self._stack[self._index]:
            return False
        del self._stack[self._index + 1 :]
        self._stack.append(copy.deepcopy(params))
        if len(self._stack) > self._max_len:
            del self._stack[0]
        self._index = len(self._stack) - 1
        return True

    def undo(self) -> dict[str, Any] | None:
        if not self.can_undo:
            return None
        self._index -= 1
        return self.current

    def redo(self) -> dict[str, Any] | None:
        if not self.can_redo:
            return None
        self._index += 1
        return self.current

    def reset(self, params: dict[str, Any]) -> None:
        self._stack = [copy.deepcopy(params)]
        self._index = 0


def launch_recipe_editor(
    recipe_path: str | Path,
    *,
    port: int = _DEFAULT_VISER_PORT,
    ground: bool = True,
    lighting: bool = True,
    float_clearance: float = _DEFAULT_FLOAT_CLEARANCE,
    convex_hulls: bool = False,
) -> None:
    """Open an interactive Viser editor for a ``PARAMS``-based Python recipe.

    - Drag 3D ``TransformControls`` gizmos or edit numeric fields to tune
      positions/orientations tagged with ``param=...`` on ``assemble``,
      ``AddDummyBody``, or ``AddSite``.
    - Tune collision approximations tagged with ``param=...`` on
      ``ApproximateWithCapsule`` / ``AABB`` / ``Sphere`` (``radius_scale``,
      ``coverage_quantile``, …).
    - Click **Save PARAMS to recipe** to rewrite only ``PARAMS = { ... }`` in
      the ``.py`` file.
    - Edit and save the ``.py`` file in your IDE to live-reload the scene in
      place without restarting Viser.
    """
    import viser

    path = Path(recipe_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Recipe file not found: {path}")

    server = viser.ViserServer(
        host="0.0.0.0", port=port, label=f"assetx edit: {path.name}"
    )
    server.scene.add_grid("/ground", width=4.0, height=4.0, cell_size=0.25)

    lock = threading.RLock()
    state: dict[str, Any] = {
        "module": None,
        "params": {},
        "asset": None,
        "model": None,
        "data": None,
        "qpos0": None,
        "joints": [],
        "joint_values": {},
        "poses": [],
        "approxs": [],
        "geom_nodes": [],
        "hull_nodes": [],
        "frame_nodes": {"link": [], "com": []},
        "gizmo_handles": {},
        "pose_inputs": {},  # param -> {"pos": handle, "rpy": handle | None}
        "approx_inputs": {},  # param -> {field: handle}
        "joint_sliders": {},
        "poses_folder": None,
        "approxs_folder": None,
        "joints_folder": None,
        "syncing_ui": False,
        "dirty_joints": False,
        "needs_rebuild": False,
        "needs_reload": False,
        "last_mtime_ns": path.stat().st_mtime_ns,
        "drag": {},  # param -> _DragSnapshot
        "history": PoseHistory({}),
        "loaded_once": False,
    }

    # --- Persistent top-level controls ---
    status_md = server.gui.add_markdown(f"**Recipe:** `{path.name}` — loading...")
    save_btn = server.gui.add_button("Save PARAMS to recipe (Ctrl+S)", color="green")
    undo_btn = server.gui.add_button("Undo (Ctrl+Z)", disabled=True)
    redo_btn = server.gui.add_button("Redo (Ctrl+Shift+Z)", disabled=True)
    reload_btn = server.gui.add_button("Reload from disk")
    reset_btn = server.gui.add_button("Reset joints (qpos0)")

    # Keyboard shortcuts via Viser's command palette API.
    undo_cmd = server.gui.add_command(
        "Undo pose edit",
        hotkey="Z",
        modifier="cmd/ctrl",
        disabled=True,
    )
    redo_cmd = server.gui.add_command(
        "Redo pose edit",
        hotkey="Z",
        modifier="cmd/ctrl+shift",
        disabled=True,
    )
    redo_y_cmd = server.gui.add_command(
        "Redo pose edit (Ctrl+Y)",
        hotkey="Y",
        modifier="cmd/ctrl",
        disabled=True,
    )
    save_cmd = server.gui.add_command(
        "Save PARAMS to recipe",
        hotkey="S",
        modifier="cmd/ctrl",
    )

    with server.gui.add_folder("Display", expand_by_default=False):
        show_gizmos = server.gui.add_checkbox("Show pose gizmos", initial_value=True)
        show_visual = server.gui.add_checkbox("Show visual geoms", initial_value=True)
        show_collision = server.gui.add_checkbox(
            "Show collision geoms", initial_value=True
        )
        collision_opacity = server.gui.add_slider(
            "Collision opacity",
            min=0.05,
            max=1.0,
            step=0.05,
            initial_value=_DEFAULT_COLLISION_OPACITY,
        )
        show_hulls = server.gui.add_checkbox(
            "Show collision convex hulls", initial_value=convex_hulls
        )
        show_link = server.gui.add_checkbox("Show link frames", initial_value=False)
        show_com = server.gui.add_checkbox("Show COM frames", initial_value=False)

    def _set_status(msg: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        status_md.content = f"**Recipe:** `{path.name}` ({stamp})  \n{msg}"

    def _sync_history_controls() -> None:
        hist: PoseHistory = state["history"]
        can_undo = hist.can_undo
        can_redo = hist.can_redo
        undo_btn.disabled = not can_undo
        undo_cmd.disabled = not can_undo
        redo_btn.disabled = not can_redo
        redo_cmd.disabled = not can_redo
        redo_y_cmd.disabled = not can_redo

    def _sync_param_inputs() -> None:
        state["syncing_ui"] = True
        try:
            for param_name, inputs in state["pose_inputs"].items():
                entry = state["params"].get(param_name)
                if not isinstance(entry, dict):
                    continue
                if "pos" in entry:
                    inputs["pos"].value = tuple(float(v) for v in entry["pos"])
                if inputs["rpy"] is not None and "rpy" in entry:
                    inputs["rpy"].value = tuple(float(v) for v in entry["rpy"])
            for param_name, inputs in state["approx_inputs"].items():
                entry = state["params"].get(param_name)
                if not isinstance(entry, dict):
                    continue
                for field_name, handle in inputs.items():
                    if field_name not in entry:
                        continue
                    value = entry[field_name]
                    if isinstance(value, (list, tuple)):
                        handle.value = tuple(float(v) for v in value)
                    else:
                        handle.value = value
        finally:
            state["syncing_ui"] = False

    def _apply_display_toggles() -> None:
        vis_v = bool(show_visual.value)
        vis_c = bool(show_collision.value)
        vis_h = bool(show_hulls.value)
        vis_g = bool(show_gizmos.value)
        vis_l = bool(show_link.value)
        vis_com = bool(show_com.value)
        col_op = _mesh_opacity(float(collision_opacity.value))

        for node in state["geom_nodes"]:
            if node.is_collision:
                node.handle.visible = vis_c
                node.handle.opacity = col_op
            else:
                node.handle.visible = vis_v
        for node in state["hull_nodes"]:
            node.handle.visible = vis_h
        for _, handle in state["frame_nodes"]["link"]:
            handle.visible = vis_l
        for _, handle in state["frame_nodes"]["com"]:
            handle.visible = vis_com
        for handle in state["gizmo_handles"].values():
            handle.visible = vis_g

    for cb in (
        show_gizmos,
        show_visual,
        show_collision,
        collision_opacity,
        show_hulls,
        show_link,
        show_com,
    ):
        cb.on_update(lambda _ev: _apply_display_toggles())

    def _sync_kinematics() -> None:
        model = state["model"]
        data = state["data"]
        if model is None or data is None:
            return
        joints = state["joints"]
        values = {
            name: float(slider.value)
            for name, slider in state["joint_sliders"].items()
        }
        state["joint_values"] = dict(values)
        if values:
            apply_rig_joint_values(model, data, values, joints)
        else:
            mujoco.mj_forward(model, data)

        for node in state["geom_nodes"]:
            node.handle.position = np.asarray(data.geom_xpos[node.geom_id], dtype=float)
            node.handle.wxyz = _geom_wxyz(data, node.geom_id)
        for node in state["hull_nodes"]:
            node.handle.position = np.asarray(data.geom_xpos[node.geom_id], dtype=float)
            node.handle.wxyz = _geom_wxyz(data, node.geom_id)
        for kind, nodes in state["frame_nodes"].items():
            for body_id, handle in nodes:
                pos, wxyz = _body_frame_pose(data, body_id, kind)  # type: ignore[arg-type]
                handle.position = pos
                handle.wxyz = wxyz

        # Keep gizmos aligned with moved targets when joints change.
        state["syncing_ui"] = True
        try:
            for pose in state["poses"]:
                handle = state["gizmo_handles"].get(pose.param)
                if handle is None:
                    continue
                pos, wxyz = target_world_pose(model, data, pose)
                handle.position = pos
                handle.wxyz = wxyz
        finally:
            state["syncing_ui"] = False

    def _clear_scene_handles() -> None:
        for node in state["geom_nodes"]:
            node.handle.remove()
        for node in state["hull_nodes"]:
            node.handle.remove()
        for nodes in state["frame_nodes"].values():
            for _, handle in nodes:
                handle.remove()
        for handle in state["gizmo_handles"].values():
            handle.remove()
        state["geom_nodes"] = []
        state["hull_nodes"] = []
        state["frame_nodes"] = {"link": [], "com": []}
        state["gizmo_handles"] = {}

    def _clear_dynamic_gui() -> None:
        for key in ("poses_folder", "approxs_folder", "joints_folder"):
            folder = state[key]
            if folder is not None:
                folder.remove()
                state[key] = None
        state["pose_inputs"] = {}
        state["approx_inputs"] = {}
        state["joint_sliders"] = {}

    def _rebuild_scene(*, rebuild_gui: bool) -> None:
        module = state["module"]
        params = copy.deepcopy(state["params"])
        asset = build_recipe_asset(module, params)
        model = compile_for_preview(asset.spec, lighting=lighting, ground=ground)
        data = mujoco.MjData(model)
        if ground:
            _float_above_ground(model, data, clearance=float_clearance)
        mujoco.mj_forward(model, data)

        qpos0 = np.array(data.qpos, dtype=float, copy=True)
        joints = list_rig_joints(model)
        # Re-apply any previously set joint slider values.
        prev_joint_values = {
            j.name: state["joint_values"][j.name]
            for j in joints
            if j.name in state["joint_values"]
        }
        if prev_joint_values:
            apply_rig_joint_values(model, data, prev_joint_values, joints)

        poses: list[EditablePose] = list(asset.metadata.get("editable_poses", ()))
        approxs: list[EditableApprox] = list(
            asset.metadata.get("editable_approximations", ())
        )

        _clear_scene_handles()

        geom_nodes: list[_ViserGeom] = []
        hull_nodes: list[_ViserGeom] = []
        for gid in range(model.ngeom):
            local = _geom_local_trimesh(model, gid)
            if local is None or local.vertices.size == 0:
                continue
            name = (
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom_{gid}"
            )
            body_id = int(model.geom_bodyid[gid])
            body_name = (
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
                or f"body_{body_id}"
            )
            r, g, b, alpha = _geom_rgba_u8(model, gid)
            is_collision = _is_collision_geom(model, gid)
            pose_kwargs = {
                "position": np.asarray(data.geom_xpos[gid], dtype=float),
                "wxyz": _geom_wxyz(data, gid),
            }
            handle = server.scene.add_mesh_simple(
                f"/robot/{body_name}/{name}",
                vertices=np.asarray(local.vertices, dtype=np.float32),
                faces=np.asarray(local.faces, dtype=np.int32),
                color=(r, g, b),
                opacity=(
                    _mesh_opacity(float(collision_opacity.value))
                    if is_collision
                    else _mesh_opacity(alpha)
                ),
                **pose_kwargs,
            )
            geom_nodes.append(
                _ViserGeom(geom_id=gid, handle=handle, is_collision=is_collision)
            )

            hull = _geom_collision_hull_trimesh(model, gid)
            if hull is None or hull.vertices.size == 0 or hull.faces.size == 0:
                continue
            hull_handle = server.scene.add_mesh_simple(
                f"/hulls/{body_name}/{name}",
                vertices=np.asarray(hull.vertices, dtype=np.float32),
                faces=np.asarray(hull.faces, dtype=np.int32),
                color=_HULL_COLOR,
                wireframe=True,
                visible=bool(show_hulls.value),
                **pose_kwargs,
            )
            hull_nodes.append(
                _ViserGeom(geom_id=gid, handle=hull_handle, is_collision=True)
            )

        axes_length = 0.08 * float(model.stat.extent)
        frame_style = {
            "link": {"axes_length": axes_length, "origin_color": (236, 236, 0)},
            "com": {"axes_length": 0.6 * axes_length, "origin_color": (230, 0, 230)},
        }
        frame_nodes: dict[str, list[tuple[int, Any]]] = {"link": [], "com": []}
        for body_id in range(1, model.nbody):
            body_name = (
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
                or f"body_{body_id}"
            )
            for kind, style in frame_style.items():
                pos, wxyz = _body_frame_pose(data, body_id, kind)  # type: ignore[arg-type]
                handle = server.scene.add_frame(
                    f"/frames/{kind}/{body_name}",
                    axes_length=style["axes_length"],
                    axes_radius=0.05 * style["axes_length"],
                    origin_radius=0.12 * style["axes_length"],
                    origin_color=style["origin_color"],
                    position=pos,
                    wxyz=wxyz,
                    visible=False,
                )
                frame_nodes[kind].append((body_id, handle))

        state["asset"] = asset
        state["model"] = model
        state["data"] = data
        state["qpos0"] = qpos0
        state["joints"] = joints
        state["poses"] = poses
        state["approxs"] = approxs
        state["geom_nodes"] = geom_nodes
        state["hull_nodes"] = hull_nodes
        state["frame_nodes"] = frame_nodes

        # Create gizmos for each EditablePose.
        gizmo_scale = float(np.clip(0.22 * float(model.stat.extent), 0.10, 0.35))
        gizmo_handles: dict[str, Any] = {}
        for pose in poses:
            pos_w, wxyz_w = target_world_pose(model, data, pose)
            param_entry = state["params"].get(pose.param, {})
            has_rpy = bool(pose.has_rotation and ("rpy" in param_entry))
            gizmo = server.scene.add_transform_controls(
                f"/gizmos/{pose.param}",
                scale=gizmo_scale,
                disable_rotations=not has_rpy,
                position=pos_w,
                wxyz=wxyz_w,
                visible=bool(show_gizmos.value),
            )
            gizmo_handles[pose.param] = gizmo

            def _make_drag_callbacks(
                _pose: EditablePose,
                _gizmo: Any,
                _has_rpy: bool,
            ) -> None:
                def _capture_snapshot() -> _DragSnapshot | None:
                    m = state["model"]
                    d = state["data"]
                    if m is None or d is None:
                        return None
                    g_pos0 = np.asarray(_gizmo.position, dtype=float).copy()
                    g_rot0 = sRot.from_quat(
                        np.asarray(_gizmo.wxyz, dtype=float), scalar_first=True
                    ).as_matrix()
                    items: list[tuple[Any, np.ndarray, np.ndarray]] = []
                    if _pose.kind == "body":
                        bid = mujoco.mj_name2id(
                            m, mujoco.mjtObj.mjOBJ_BODY, _pose.target
                        )
                        if bid >= 0:
                            desc = descendant_body_ids(m, bid)
                            for node in (*state["geom_nodes"], *state["hull_nodes"]):
                                if int(m.geom_bodyid[node.geom_id]) in desc:
                                    p0 = np.asarray(
                                        node.handle.position, dtype=float
                                    ).copy()
                                    r0 = sRot.from_quat(
                                        np.asarray(node.handle.wxyz, dtype=float),
                                        scalar_first=True,
                                    ).as_matrix()
                                    items.append((node.handle, p0, r0))
                            for nodes in state["frame_nodes"].values():
                                for b_id, f_handle in nodes:
                                    if b_id in desc:
                                        p0 = np.asarray(
                                            f_handle.position, dtype=float
                                        ).copy()
                                        r0 = sRot.from_quat(
                                            np.asarray(f_handle.wxyz, dtype=float),
                                            scalar_first=True,
                                        ).as_matrix()
                                        items.append((f_handle, p0, r0))
                    snap = _DragSnapshot(
                        gizmo_pos0=g_pos0, gizmo_rot0=g_rot0, items=items
                    )
                    state["drag"][_pose.param] = snap
                    return snap

                @_gizmo.on_update
                async def _on_gizmo_event(ev: Any) -> None:
                    phase = getattr(ev, "phase", "update")
                    with lock:
                        if state["syncing_ui"]:
                            return
                        if phase == "start":
                            _capture_snapshot()
                            return
                        if phase == "end":
                            state["drag"].pop(_pose.param, None)
                            state["history"].push(state["params"])
                            _sync_history_controls()
                            state["needs_rebuild"] = True
                            return

                        m = state["model"]
                        d = state["data"]
                        if m is None or d is None:
                            return
                        g_pos = np.asarray(_gizmo.position, dtype=float)
                        g_wxyz = np.asarray(_gizmo.wxyz, dtype=float)
                        new_entry = world_to_param_pose(
                            m,
                            d,
                            _pose,
                            g_pos,
                            g_wxyz,
                            include_rotation=_has_rpy,
                        )
                        existing = state["params"].get(_pose.param)
                        if isinstance(existing, dict):
                            merged = dict(existing)
                            merged.update(new_entry)
                            state["params"][_pose.param] = merged
                        else:
                            state["params"][_pose.param] = new_entry

                        # Live-move subtree meshes during drag.
                        snap: _DragSnapshot | None = state["drag"].get(_pose.param)
                        if snap is None:
                            snap = _capture_snapshot()
                        if snap is not None and snap.items:
                            g_rot = sRot.from_quat(
                                g_wxyz, scalar_first=True
                            ).as_matrix()
                            delta_rot = g_rot @ snap.gizmo_rot0.T
                            for h, p0, r0 in snap.items:
                                h.position = g_pos + delta_rot @ (p0 - snap.gizmo_pos0)
                                h.wxyz = sRot.from_matrix(delta_rot @ r0).as_quat(
                                    scalar_first=True
                                )

                        # Sync numeric GUI inputs without triggering rebuild.
                        inputs = state["pose_inputs"].get(_pose.param)
                        if inputs is not None:
                            state["syncing_ui"] = True
                            try:
                                inputs["pos"].value = tuple(new_entry["pos"])
                                if inputs["rpy"] is not None and "rpy" in new_entry:
                                    inputs["rpy"].value = tuple(new_entry["rpy"])
                            finally:
                                state["syncing_ui"] = False

            _make_drag_callbacks(pose, gizmo, has_rpy)

        state["gizmo_handles"] = gizmo_handles

        if rebuild_gui:
            _clear_dynamic_gui()
            poses_folder = server.gui.add_folder("Poses", expand_by_default=True)
            state["poses_folder"] = poses_folder
            with poses_folder:
                if not poses:
                    server.gui.add_markdown(
                        "_No editable poses tagged with `param=...`._"
                    )
                for pose in poses:
                    entry = state["params"].get(pose.param, {})
                    pos_init = tuple(float(v) for v in entry.get("pos", (0.0, 0.0, 0.0)))
                    has_rpy = bool(pose.has_rotation and ("rpy" in entry))
                    frame_desc = (
                        f"parent: `{pose.parent}`"
                        if pose.align_to is None
                        else f"parent: `{pose.parent}`, align: `{pose.align_to}`"
                    )
                    with server.gui.add_folder(
                        f"{pose.param} ({pose.target})", expand_by_default=True
                    ):
                        server.gui.add_markdown(f"_{frame_desc}_")
                        pos_input = server.gui.add_vector3(
                            "pos (m)",
                            initial_value=pos_init,
                            step=0.005,
                        )
                        rpy_input = None
                        if has_rpy:
                            rpy_init = tuple(
                                float(v) for v in entry.get("rpy", (0.0, 0.0, 0.0))
                            )
                            rpy_input = server.gui.add_vector3(
                                "rpy (rad)",
                                initial_value=rpy_init,
                                step=0.02,
                            )

                        def _bind_numeric(
                            _param: str, _pos_in: Any, _rpy_in: Any
                        ) -> None:
                            def _on_num(ev: Any) -> None:
                                if getattr(ev, "client_id", None) is None:
                                    return
                                with lock:
                                    if state["syncing_ui"]:
                                        return
                                    cur = dict(state["params"].get(_param, {}))
                                    cur["pos"] = [
                                        _clean_float(v, 4) for v in _pos_in.value
                                    ]
                                    if _rpy_in is not None:
                                        cur["rpy"] = [
                                            _clean_float(v, 4) for v in _rpy_in.value
                                        ]
                                    state["params"][_param] = cur
                                    state["history"].push(state["params"])
                                    _sync_history_controls()
                                    state["needs_rebuild"] = True

                            _pos_in.on_update(_on_num)
                            if _rpy_in is not None:
                                _rpy_in.on_update(_on_num)

                        _bind_numeric(pose.param, pos_input, rpy_input)
                        state["pose_inputs"][pose.param] = {
                            "pos": pos_input,
                            "rpy": rpy_input,
                        }

            approxs_folder = server.gui.add_folder(
                "Approximations", expand_by_default=True
            )
            state["approxs_folder"] = approxs_folder
            with approxs_folder:
                if not approxs:
                    server.gui.add_markdown(
                        "_No approximations tagged with `param=...`._"
                    )
                for approx in approxs:
                    entry = state["params"].get(approx.param, {})
                    if not isinstance(entry, dict) or not entry:
                        continue
                    target_hint = ", ".join(approx.targets[:4])
                    if len(approx.targets) > 4:
                        target_hint += ", …"
                    with server.gui.add_folder(
                        f"{approx.param} ({approx.kind})", expand_by_default=True
                    ):
                        server.gui.add_markdown(f"_geoms: `{target_hint}`_")
                        field_handles: dict[str, Any] = {}
                        for field_name, field_val in entry.items():
                            handle = _add_approx_field_widget(
                                server, field_name, field_val
                            )
                            field_handles[field_name] = handle

                        def _bind_approx(
                            _param: str, _handles: dict[str, Any]
                        ) -> None:
                            def _on_approx(ev: Any) -> None:
                                if getattr(ev, "client_id", None) is None:
                                    return
                                with lock:
                                    if state["syncing_ui"]:
                                        return
                                    cur = dict(state["params"].get(_param, {}))
                                    for name, h in _handles.items():
                                        cur[name] = _coerce_approx_value(
                                            cur.get(name), h.value
                                        )
                                    state["params"][_param] = cur
                                    state["history"].push(state["params"])
                                    _sync_history_controls()
                                    state["needs_rebuild"] = True

                            for h in _handles.values():
                                h.on_update(_on_approx)

                        _bind_approx(approx.param, field_handles)
                        state["approx_inputs"][approx.param] = field_handles

            joints_folder = server.gui.add_folder("Joints", expand_by_default=False)
            state["joints_folder"] = joints_folder
            with joints_folder:
                if not joints:
                    server.gui.add_markdown("_No hinge/slide joints to rig._")
                for joint in joints:
                    init_val = prev_joint_values.get(
                        joint.name,
                        float(
                            np.clip(
                                data.qpos[joint.qpos_adr], joint.lower, joint.upper
                            )
                        ),
                    )
                    slider = server.gui.add_slider(
                        joint.name,
                        min=joint.lower,
                        max=joint.upper,
                        step=joint.step,
                        initial_value=init_val,
                        hint=joint.kind,
                    )

                    def _on_joint(ev: Any) -> None:
                        if getattr(ev, "client_id", None) is None:
                            return
                        with lock:
                            state["dirty_joints"] = True

                    slider.on_update(_on_joint)
                    state["joint_sliders"][joint.name] = slider

        _apply_display_toggles()

    def _reload_from_disk() -> None:
        try:
            module = load_recipe_module(path)
            params = read_recipe_params(path)
            state["module"] = module
            state["params"] = params
            if state["loaded_once"]:
                state["history"].push(params)
            else:
                state["history"].reset(params)
                state["loaded_once"] = True
            _sync_history_controls()
            _rebuild_scene(rebuild_gui=True)
            _set_status(
                f"Loaded {len(state['poses'])} pose(s), "
                f"{len(state['approxs'])} approximation(s). "
                "Drag gizmos or edit the file."
            )
        except Exception as exc:
            tb = traceback.format_exc(limit=4)
            print(f"[assetx edit] Reload error:\n{tb}", file=sys.stderr)
            _set_status(f"**Reload error:** `{type(exc).__name__}: {exc}`")

    def _do_save(_ev: Any = None) -> None:
        with lock:
            params_copy = copy.deepcopy(state["params"])
        try:
            write_recipe_params(path, params_copy)
            with lock:
                state["last_mtime_ns"] = path.stat().st_mtime_ns
            _set_status("Saved `PARAMS` to recipe file.")
            print(f"[assetx edit] Saved PARAMS -> {path}")
        except Exception as exc:
            print(f"[assetx edit] Save error: {exc}", file=sys.stderr)
            _set_status(f"**Save error:** `{type(exc).__name__}: {exc}`")

    def _do_undo(_ev: Any = None) -> None:
        with lock:
            restored = state["history"].undo()
            if restored is None:
                return
            state["params"] = restored
            _sync_param_inputs()
            _sync_history_controls()
            state["needs_rebuild"] = True

    def _do_redo(_ev: Any = None) -> None:
        with lock:
            restored = state["history"].redo()
            if restored is None:
                return
            state["params"] = restored
            _sync_param_inputs()
            _sync_history_controls()
            state["needs_rebuild"] = True

    save_btn.on_click(_do_save)
    save_cmd.on_trigger(_do_save)
    undo_btn.on_click(_do_undo)
    undo_cmd.on_trigger(_do_undo)
    redo_btn.on_click(_do_redo)
    redo_cmd.on_trigger(_do_redo)
    redo_y_cmd.on_trigger(_do_redo)

    @reload_btn.on_click
    def _on_reload(_ev: Any) -> None:
        with lock:
            state["needs_reload"] = True

    @reset_btn.on_click
    def _on_reset(_ev: Any) -> None:
        with lock:
            model = state["model"]
            data = state["data"]
            qpos0 = state["qpos0"]
            if model is None or data is None or qpos0 is None:
                return
            data.qpos[:] = qpos0
            data.qvel[:] = 0.0
            mujoco.mj_forward(model, data)
            for joint in state["joints"]:
                slider = state["joint_sliders"].get(joint.name)
                if slider is not None:
                    slider.value = float(
                        np.clip(data.qpos[joint.qpos_adr], joint.lower, joint.upper)
                    )
            state["dirty_joints"] = True

    # Initial load.
    _reload_from_disk()
    print(f"Viser recipe editor: http://localhost:{port}  (watching {path}, Ctrl+C to exit)")

    last_watch = time.monotonic()
    try:
        while True:
            now = time.monotonic()
            if now - last_watch >= 0.25:
                last_watch = now
                try:
                    mtime_ns = path.stat().st_mtime_ns
                except FileNotFoundError:
                    mtime_ns = state["last_mtime_ns"]
                with lock:
                    if mtime_ns != state["last_mtime_ns"]:
                        state["last_mtime_ns"] = mtime_ns
                        state["needs_reload"] = True

            do_reload = False
            do_rebuild = False
            do_sync = False
            with lock:
                if state["needs_reload"]:
                    state["needs_reload"] = False
                    state["needs_rebuild"] = False
                    do_reload = True
                elif state["needs_rebuild"]:
                    state["needs_rebuild"] = False
                    do_rebuild = True
                elif state["dirty_joints"]:
                    state["dirty_joints"] = False
                    do_sync = True

            if do_reload:
                _reload_from_disk()
            elif do_rebuild:
                try:
                    _rebuild_scene(rebuild_gui=False)
                    _set_status("Updated poses (unsaved — click Save to write `PARAMS`).")
                except Exception as exc:
                    print(f"[assetx edit] Rebuild error: {exc}", file=sys.stderr)
                    _set_status(f"**Rebuild error:** `{type(exc).__name__}: {exc}`")
            elif do_sync:
                _sync_kinematics()

            time.sleep(1.0 / 30.0)
    except KeyboardInterrupt:
        print("\nStopping Viser recipe editor.")
    finally:
        server.stop()
