"""Build the Deep Robotics M20S wheeled quadruped from the vendor MJCF.

The vendor file is a scene (floor, light, motors, IMU) around primitive
collisions. This recipe keeps the robot, drops the scene, and turns cylinders
into capsules except the wheels. A wheel cylinder is 9 cm in radius and 2.7 cm
in half-length; a capsule would add hemispherical caps and make a 23 cm tire.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from assetx import (
    Compose,
    FitRoundedWheels,
    MujocoAsset,
    NormalizeGeomNames,
    NormalizeJointNames,
    RemoveActuators,
    RemoveGeoms,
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

DEEP_M20S = (
    "https://github.com/DeepRoboticsLab/deep_robotics_model/tree/"
    "a547a0289deb7cda23578b252b4d54debfdcec19/M20S/mjcf"
)
M20S_MJCF = "M20S.xml"

PARAMS: dict = {}

_VENDOR_CACHE: dict[str, Path] = {}


def _vendor_dir() -> Path:
    cached = _VENDOR_CACHE.get("dir")
    if cached is None:
        cached = fetch_vendor(DEEP_M20S)
        _VENDOR_CACHE["dir"] = cached
    return cached


def build_m20s(vendor_dir: Path, params: dict = PARAMS) -> MujocoAsset:
    del params
    return Compose(
        [
            NormalizeGeomNames(),
            NormalizeJointNames(),
            RemoveSensors(names=[".*"]),
            RemoveActuators(names=[".*"]),
            RemoveSceneSettings(),
            RemoveGeoms(["floor"]),
            # Wheel half-length is 2.7 cm against a 9 cm radius, so a capsule
            # would add caps and turn the tire into a 23 cm ball.
            ReplaceCylinderWithCapsule(exclude=[".*_wheel"]),
            FitRoundedWheels(
                [[f"{leg}_wheel_collision0"] for leg in ("fl", "fr", "hl", "hr")]
            ),
        ]
    ).transform(MujocoAsset.from_file(vendor_dir / M20S_MJCF))


def build(params: dict = PARAMS) -> MujocoAsset:
    """Recipe entrypoint for ``assetx edit examples/m20s.py``."""
    return build_m20s(_vendor_dir(), params=params)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=_ARTIFACTS / "m20s",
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

    vendor_dir = fetch_vendor(DEEP_M20S, method=fetch_method_from_args(args))
    print(f"Using M20S vendor: {vendor_dir / M20S_MJCF}")
    robot = build_m20s(vendor_dir)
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
