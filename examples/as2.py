from __future__ import annotations

import argparse
from pathlib import Path

from assetx import (
    Compose,
    GeomsToBody,
    MujocoAsset,
    NormalizeGeomNames,
    NormalizeJointNames,
    RemoveActuators,
    RemoveSceneSettings,
    RemoveSensors,
    ReplaceCylinderWithCapsule,
    add_editor_cli_options,
    launch_preview,
    run_editor_if_requested,
)
from assetx.fetch import add_fetch_argument, fetch_method_from_args
from assetx.vendor import fetch_vendor

_ARTIFACTS = Path("artifacts")

UNITREE_AS2 = (
    "https://github.com/unitreerobotics/unitree_ros/tree/"
    "38a9b00ecbff0b70e85a7627eb9c65db9a2341f7/robots/as2_description"
)
AS2_MJCF = "as2.xml"

PARAMS: dict = {}

_VENDOR_CACHE: dict[str, Path] = {}

_FOOT_GEOM_GROUPS = (
    ("FL", "FL_calf_collision3", "FL_calf_visual1"),
    ("FR", "FR_calf_collision3", "FR_calf_visual1"),
    ("RL", "RL_calf_collision3", "RL_calf_visual1"),
    ("RR", "RR_calf_collision3", "RR_calf_visual1"),
)


def _vendor_dir() -> Path:
    cached = _VENDOR_CACHE.get("dir")
    if cached is None:
        cached = fetch_vendor(UNITREE_AS2)
        _VENDOR_CACHE["dir"] = cached
    return cached


def build_as2(vendor_dir: Path, params: dict = PARAMS) -> MujocoAsset:
    del params  # no independent pose/approx params yet
    asset = MujocoAsset.from_file(vendor_dir / AS2_MJCF)
    transform = Compose([
        NormalizeGeomNames(),
        NormalizeJointNames(),
        RemoveSensors(names=[".*pos", ".*torque", "imu.*", ".*vel"]),
        RemoveActuators(names=[".*"]),
        RemoveSceneSettings(),
        *(
            GeomsToBody([collision, visual], f"{prefix}_foot", mass=0.05)
            for prefix, collision, visual in _FOOT_GEOM_GROUPS
        ),
        # PhysX cylinder-vs-mesh contacts omit the triangle index and spam
        # getMaterialFromInternalFaceIndex. Capsules keep the same size and axis.
        ReplaceCylinderWithCapsule(),
    ])
    return transform.transform(asset)


def build(params: dict = PARAMS) -> MujocoAsset:
    """Recipe entrypoint for ``assetx edit examples/as2.py``."""
    return build_as2(_vendor_dir(), params=params)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a Unitree AS2 MJCF asset.")
    parser.add_argument(
        "--output",
        type=Path,
        default=_ARTIFACTS / "as2",
        help="Write model.xml and meshes here.",
    )
    parser.add_argument("--no-viewer", action="store_true", help="Disable the viewer.")
    parser.add_argument(
        "--viser",
        action="store_true",
        help="Use the Viser browser preview instead of the MuJoCo viewer.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Viser HTTP port when --viser or --edit is set (default: 8080).",
    )
    parser.add_argument(
        "--convex-hulls",
        action="store_true",
        help="With --viser/--edit, show MuJoCo collision-mesh convex hull wireframes.",
    )
    add_editor_cli_options(parser)
    add_fetch_argument(parser)
    args = parser.parse_args()
    if run_editor_if_requested(args, __file__):
        return

    vendor_dir = fetch_vendor(UNITREE_AS2, method=fetch_method_from_args(args))
    print(f"Using AS2 vendor: {vendor_dir / AS2_MJCF}")
    robot = build_as2(vendor_dir)
    saved = robot.save(args.output)
    print(saved.xml_path)

    if args.no_viewer:
        return

    launch_preview(
        robot,
        viewer="viser" if args.viser else "mujoco",
        port=args.port,
        convex_hulls=args.convex_hulls,
    )


if __name__ == "__main__":
    main()
